"""The plugin manifest must be YAML Hermes can read, checked without a YAML library."""
from pathlib import Path
import re
import unittest

MANIFEST = Path(__file__).resolve().parents[1] / 'plugin.yaml'
KEYS = {'name', 'version', 'description', 'author', 'requires_hermes', 'kind'}


class ManifestTest(unittest.TestCase):
    def test_every_line_is_one_plain_or_quoted_scalar(self):
        seen = set()
        for line in MANIFEST.read_text().splitlines():
            match = re.fullmatch(r'([a-z_]+): (.+)', line)
            self.assertIsNotNone(match, line)
            key, value = match.groups()
            seen.add(key)
            if re.fullmatch(r'"[^"\\]*"', value):
                continue
            # An unquoted value ends at ": " or " #" for a YAML parser, and may not start a
            # quote, a list or a mapping.
            self.assertNotRegex(value, r': | #|:$', line)
            self.assertNotRegex(value, r'^[\'"\[{>|*&!%@`-]', line)
        self.assertEqual(seen, KEYS)

    def test_name_is_the_folder_hermes_installs_into(self):
        self.assertIn('name: hermes-memory\n', MANIFEST.read_text())


if __name__ == '__main__':
    unittest.main()
