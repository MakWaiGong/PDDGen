"""Offline tests with fixed fake bytes, isolated from all actual datasets."""
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from scripts import benchmark as b


class Demo(io.BytesIO):
    status = 200
    headers = {'Content-Length': '4'}

    def geturl(self):
        return 'https://example.invalid/sample'


class DownloadTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name).resolve()
        self.row = {'file':'sample','source':'toy','group':'meta','bytes':4,'gate':'terms_review',
                    'url':'https://example.invalid/sample','checksum':'sha512:'+hashlib.sha512(b'test').hexdigest()}
        self.file = self.base/'raw'/'toy'/'sample'
        self.staged = self.base/'incoming'/'sample.part'

    def open(self, request, timeout):
        return Demo(b'test')

    def test_plan_and_published_hashes(self):
        items = b.rows()
        self.assertEqual(len(items), 35)
        self.assertEqual(sum(i['group'] in b.PINNED for i in items), 14)
        self.assertEqual(sum(i['bytes'] for i in items if i['group']=='meta'),47211759)
        with patch('sys.argv',['benchmark.py']),patch.object(b,'build_opener',side_effect=AssertionError):
            with patch('sys.stdout',new_callable=io.StringIO) as s:
                self.assertEqual(0,b.main())
                self.assertIn('PLAN ONLY',s.getvalue())

    def test_download_verified_then_no_repeat(self):
        self.assertEqual('sha512-ok', b.fetch_one(self.row,self.base,self))
        self.assertFalse(self.staged.exists())
        self.assertEqual(self.file.read_bytes(),b'test')
        self.assertEqual('already-verified',b.fetch_one(self.row,self.base,None))

    def test_preserve_failed_digest(self):
        self.row['checksum']='sha512:'+'0'*128
        with self.assertRaises(ValueError):
            b.fetch_one(self.row,self.base,self)
        self.assertFalse(self.file.exists())
        self.assertEqual(self.staged.read_bytes(),b'test')
        with self.assertRaises(FileExistsError):
            b.fetch_one(self.row,self.base,None)

    def test_existing_file_not_replaced(self):
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(b'xxxx')
        with self.assertRaises(FileExistsError):
            b.fetch_one(self.row,self.base,None)
        self.assertEqual(b'xxxx',self.file.read_bytes())

    def test_reject_unapproved_and_mixed_groups(self):
        for args in (['--fetch'],['--fetch','--group','meta'],['--fetch','--group','prism_primary','--reviewed-terms-and-storage']):
            with patch('sys.argv',['benchmark.py',*args]),patch('sys.stderr',new_callable=io.StringIO),self.assertRaises(SystemExit) as cm:
                b.main()
            self.assertEqual(cm.exception.code,2)

    def test_blocked_resource_not_fetched(self):
        self.row['group']='hcc_dev'
        with self.assertRaises(ValueError):
            b.fetch_one(self.row,self.base,None)
        self.assertFalse(self.file.exists())

    def test_truncated_response_never_promoted(self):
        with patch.object(self,'open',return_value=Demo(b'xyz')),self.assertRaises(EOFError):
            b.fetch_one(self.row,self.base,self)
        self.assertFalse(self.file.exists())
        self.assertEqual(self.staged.read_bytes(),b'xyz')

    def test_manifest_tamper(self):
        changed=self.base/'changed.json'
        changed.write_bytes(b.MANIFEST.read_bytes().replace(b'GSE92742',b'GSE12345'))
        with patch.object(b,'MANIFEST',changed),self.assertRaises(ValueError):
            b.rows()
