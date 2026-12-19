"""Single-component SMILES prefix constraints for the existing character VAE.

Organic subset atoms, Cl/Br, branches, single-digit rings and common bonds.
Brackets also support H, Si, Se, se, isotopes, @/@@, H counts and charges.
No mixtures, wildcards, atom maps, % labels or extended stereochemistry. This
is syntax only: valence, aromaticity, stereo and sanitization still need RDKit.
"""

from __future__ import annotations

from functools import lru_cache
import math

import torch

from .molecule import MoleculeVAE, _ALPHABET, _BOS, _CHAR_ID, _EOS, _PAD


_ATOMS = "BCNOPSFIbcnops"
_DIGITS = "0123456789"
_BONDS = "-=#:/\\"
_EXTEND = {"C": "l", "B": "r"}


def _bracket_rules():
    # Build the optional suffixes backwards; the empty state means ']' emitted.
    rules = {"end": {"]": ""}}
    rules["charge"] = rules["end"] | dict.fromkeys(_DIGITS[1:], "end")
    rules["count"] = rules["end"] | dict.fromkeys("+-", "charge")
    rules["H"] = rules["count"] | dict.fromkeys(_DIGITS[1:], "count")
    rules["@@"] = rules["count"] | {"H": "H"}
    rules["@"] = rules["@@"] | {"@": "@@"}
    rules["atom"] = rules["@@"] | {"@": "@"}
    elements = dict.fromkeys(_ATOMS, "atom")
    elements["H"] = "count"  # bare hydrogen takes a charge, not stereo or more H
    for first, suffixes in (_EXTEND | {"S": "ie", "s": "e"}).items():
        elements[first] = first
        rules[first] = rules["atom"] | dict.fromkeys(suffixes, "atom")
    rules["iso3"] = elements
    for i in range(3):
        rules[f"iso{i}"] = elements | dict.fromkeys(_DIGITS, f"iso{i+1}")
    rules["iso0"]["0"] = "iso3"  # a lone zero is allowed, not a leading zero
    return rules


_BRACKET = _bracket_rules()


@lru_cache(None)
def _needed(stage: str) -> int:
    """Shortest path to the closing bracket in the acyclic rules above."""
    return 1 + min(map(_needed, _BRACKET[stage].values())) if stage else 0


class _Prefix:
    def __init__(self):
        self.current = self.atoms = 0
        self.branches: list[int] = []
        self.rings: dict[str, tuple[int, str]] = {}
        self.edges: set[tuple[int, int]] = set()
        self.need_atom = True  # start or immediately inside a new branch
        self.bond = self.extension = self.bracket = ""

    def complete(self) -> bool:
        return not (self.need_atom or self.bond or self.bracket or self.branches or self.rings)

    def _edge(self, other: int) -> tuple[int, int]:
        return min(self.current, other), max(self.current, other)

    def choices(self, remaining: int) -> str:
        # Reserve one character per open branch and ring. This is a lower bound,
        # not a completion search: conflicting ring endpoints may exhaust a row.
        room = remaining - len(self.branches) - len(self.rings)
        if room < 0:
            return ""
        if self.bracket:
            return "".join(ch for ch, dst in _BRACKET[self.bracket].items() if _needed(dst) < room)

        out = _ATOMS if room else ""
        if room >= 3:
            out += "["
        if self.current and not self.bond and room >= 2:
            out += _BONDS
        if self.need_atom:
            return out
        if not self.bond:
            if self.branches:
                out += ")"
            if room:
                out += self.extension
            if room >= 3:
                out += "("

        # Direction markers are supported on chain bonds, not ring labels.
        if self.bond in ("/", "\\"):
            return out
        if room >= (2 if self.branches else 4):  # unbranched new ring needs two more atoms
            out += _DIGITS if not self.rings else "".join(d for d in _DIGITS if d not in self.rings)
        for digit, (source, bond) in self.rings.items():
            if source == self.current or self._edge(source) in self.edges:
                continue
            if not bond or not self.bond or bond == self.bond:
                out += digit
                if room == 1 and not self.bond:  # one optional bond before closure
                    out += bond or "-=#:"
        return out

    def push(self, ch: str) -> None:
        """Consume exactly one character already admitted by choices()."""
        self.extension = ""
        if self.bracket:
            self.bracket = _BRACKET[self.bracket][ch]
            if self.bracket:
                return
        elif ch == "[":
            self.bracket = "iso0"
            return
        elif ch in "lr":  # extend the previous atom, do not add another vertex
            return
        elif ch in _BONDS:
            self.bond = ch
            return
        elif ch == "(":
            self.branches.append(self.current)
            self.need_atom = True
            return
        elif ch == ")":
            self.current = self.branches.pop()
            return
        elif ch in _DIGITS:
            if ch in self.rings:
                source, _ = self.rings.pop(ch)
                self.edges.add(self._edge(source))
            else:
                self.rings[ch] = self.current, self.bond
            self.bond = ""
            return
        else:
            self.extension = _EXTEND.get(ch, "")

        self.atoms += 1
        if self.current:
            self.edges.add((self.current, self.atoms))
        self.current = self.atoms
        self.need_atom = False
        self.bond = ""


def accepts(text: str) -> bool:
    """Check syntax under the same prefix rules, independent of a VAE length cap."""
    if not isinstance(text, str):
        return False
    state = _Prefix()
    for i, ch in enumerate(text):
        if ch not in state.choices(len(text) - i):
            return False
        state.push(ch)
    return state.complete()


@lru_cache(2048)
def _mask(chars: str, complete: bool) -> bytes:
    row = bytearray(len(_ALPHABET) + 1)
    row[0] = complete
    for ch in chars:
        row[_CHAR_ID[ch] - _EOS] = 1
    return bytes(row)


@torch.no_grad()
def generate(vae: MoleculeVAE, z: torch.Tensor, *, temperature: float,
             generator: torch.Generator) -> list[str | None]:
    """One masked decode per row; never repair, retry, deduplicate or change VAE mode.

    Zero temperature is greedy. Only the supplied generator is used for noise.
    Nonfinite rows, empty choice sets and missing EOS produce None in place.
    """
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if z.ndim != 2 or z.size(1) != vae.latent_dim:
        raise ValueError("z must have shape [batch, latent_dim]")
    if not len(z):
        return []

    context = vae.condition(z).tanh().unsqueeze(1)
    hidden = context.transpose(0, 1)
    prefix = torch.full((len(z), 1), _BOS, dtype=torch.long, device=z.device)
    finite = torch.isfinite(z).all(dim=1)
    states: list[_Prefix | None] = [_Prefix() for _ in range(len(z))]
    text: list[list[str]] = [[] for _ in states]
    results: list[str | None] = [None] * len(z)
    for step in range(vae.max_length + 1):  # EOS has its own slot
        logits, hidden = vae._decode(prefix, context, hidden)
        scores = logits[:, 0].float()
        remaining = vae.max_length - step
        rows = bytearray().join(_mask(s.choices(remaining), s.complete()) if s else _mask("", False)
                                for s in states)
        allowed = torch.frombuffer(rows, dtype=torch.bool).view_as(scores).to(z.device)
        usable = finite & torch.isfinite(scores).all(dim=1) & allowed.any(dim=1)
        scores = scores.masked_fill(~allowed, -torch.inf).masked_fill(~usable[:, None], 0.0)
        if temperature:
            # Same Gumbel-max draw as MoleculeVAE.generate, centered AFTER masking.
            noise = torch.empty_like(scores, device=generator.device).exponential_(generator=generator)
            limits = torch.finfo(scores.dtype)
            scale = min(max(temperature, limits.tiny), limits.max)
            scores = (scores - scores.amax(dim=1, keepdim=True)) / scale - noise.log_().to(z.device)
        token = (scores.argmax(dim=1) + _EOS).masked_fill(~usable, _PAD)
        prefix = token.unsqueeze(1)
        # One batched device-to-host transfer per step, not per row or candidate.
        for i, value in enumerate(token.tolist()):
            if value == _EOS:
                results[i] = "".join(text[i])
            if value <= _EOS:
                states[i] = None
            else:
                ch = _ALPHABET[value - _EOS - 1]
                state = states[i]
                assert state is not None
                state.push(ch)
                text[i].append(ch)
        if not any(states):
            break
    return results
