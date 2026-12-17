"""CPU-only regression checks for the Windows CUDA build helpers."""
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import cuda_targets as targets


class Targets(unittest.TestCase):
    available = {75, 80, 86, 89, 90, 100, 103, 120, 121}

    def test_geforce_targets(self):
        for spec, sm in [("8.6", 86), ("89", 89), ("12.0", 120)]:
            with self.subTest(spec=spec):
                self.assertEqual(targets.select(spec, self.available), f"{sm}-real;{sm}-virtual")

    def test_architectures_are_sorted_deduplicated_and_keep_one_ptx(self):
        self.assertEqual(targets.select("120; 8.6,89,86", self.available),
                         "86-real;89-real;120-real;86-virtual")
        self.assertEqual(targets.select("8.0,9.0,10.0", self.available),
                         "80-real;90-real;100-real;80-virtual")

    def test_unavailable_or_malformed_architectures(self):
        for spec in ("", "7.5", "9.9", "86,,89", "3060", "8.60", "8;9", "120a", "86;OFF"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                targets.select(spec, self.available)

    def test_cache_and_image_coverage(self):
        with tempfile.TemporaryDirectory() as base:
            cache = Path(base) / "CMakeCache.txt"
            cache.write_text("CMAKE_CUDA_ARCHITECTURES:STRING=86;89-real;120-real\n", encoding="utf-8")
            expected = targets.configured(cache)
            self.assertEqual(expected, ({"86", "89", "120"}, {"86"}))
        ptx = Counter({"86": 51})
        native = Counter({"86": 51, "89": 51, "120": 51, "120f": 3})
        targets.check(expected, (native, ptx))
        for entry in (Counter({"89": 51}), native - Counter({"86": 1}), native - Counter({"120": 51})):
            with self.assertRaises(ValueError):
                targets.check(expected, (entry, ptx))
        with self.assertRaises(ValueError):
            targets.check(expected, (native, Counter()))
        with self.assertRaises(ValueError):
            targets.check(expected, (native, Counter({"86": 50})))
        targets.check(expected, (native + Counter({"120": 2}), ptx))

    def test_image_listing_with_separate_blackwell_objects(self):
        with patch.object(targets, "run", side_effect=[
            "ELF file 1: splash_cuda.1.sm_120.cubin\nELF file 2: splash_cuda.2.sm_120f.cubin\n",
            "PTX file 1: splash_cuda.1.sm_80.ptx\n",
        ]):
            self.assertEqual(targets.images(Path("cuobjdump"), Path("splash_cuda.dll")),
                             (Counter({"120": 1, "120f": 1}), Counter({"80": 1})))


if __name__ == "__main__":
    unittest.main()
