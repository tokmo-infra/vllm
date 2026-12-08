"""Offline inventory tests; never executed on the inference path."""
import importlib.util
import runpy
import tempfile
import unittest
from pathlib import Path

verify = runpy.run_path(str(Path(__file__).with_name('verify-running.py')))['verify_inventory']


class InventoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.site = Path(self.tmp.name)
        self.pkg = self.site / 'vllm'
        self.pkg.mkdir()
        self.source = self.pkg / 'locked.py'
        self.source.touch()
        self.expected = {'vllm/locked.py': 'locked-by-caller'}

    def test_only_locked_native_and_backed_bytecode(self):
        native = self.pkg / 'legit.abi3.so'
        native.touch()
        pyc = Path(importlib.util.cache_from_source(str(self.source)))
        pyc.parent.mkdir()
        pyc.touch()
        verify(self.site, self.expected | {'vllm/legit.abi3.so': 'locked-by-caller'})

    def test_extra_module_elf_or_orphan_pyc(self):
        for rel in ['injected.py', '_injected.abi3.so', '__pycache__/orphan.cpython-314.pyc']:
            with self.subTest(rel=rel):
                target = self.pkg / rel
                target.parent.mkdir(exist_ok=True)
                target.touch()
                try:
                    with self.assertRaises(ValueError):
                        verify(self.site, self.expected)
                finally:
                    target.unlink()

    def test_linked_directory(self):
        (self.pkg / 'shadow').symlink_to(self.site, target_is_directory=True)
        with self.assertRaises(ValueError):
            verify(self.site, self.expected)


if __name__ == '__main__':
    unittest.main()
