import sys
import os
# Temporarily remove current dir from sys.path to prevent shadowing standard library
_cwd = os.getcwd()
_script_dir = os.path.dirname(os.path.abspath(__file__))
if '' in sys.path: sys.path.remove('')
if _cwd in sys.path: sys.path.remove(_cwd)
if _script_dir in sys.path: sys.path.remove(_script_dir)

import unittest

# Restore path so we can import our local modules
sys.path.insert(0, _script_dir)
from START_HERE import parse_triples, constrain_b

class TestOntologyCore(unittest.TestCase):
    
    def test_parse_triples_valid_json(self):
        """Test if the parser can handle perfectly formatted JSON."""
        raw_output = '[\n  ["electric vehicle", "is-a", "vehicle"],\n  ["battery", "part_of", "electric vehicle"]\n]'
        triples = parse_triples(raw_output)
        self.assertEqual(len(triples), 2)
        self.assertEqual(triples[0], ["electric vehicle", "is-a", "vehicle"])
        
    def test_parse_triples_markdown_wrapped(self):
        """Test if the parser can extract JSON hidden inside markdown blocks or noisy LLM output."""
        raw_output = "Here are the triples:\\n```json\\n[[\"dog\", \"is-a\", \"animal\"]]\\n```\\nHope this helps!"
        triples = parse_triples(raw_output)
        self.assertEqual(len(triples), 1)
        self.assertEqual(triples[0], ["dog", "is-a", "animal"])
        
    def test_parse_triples_line_by_line_fallback(self):
        """Test the regex fallback for when the LLM completely fails to output a JSON array."""
        raw_output = '"cat", "is-a", "feline"\n"feline", "is-a", "mammal"'
        triples = parse_triples(raw_output)
        self.assertEqual(len(triples), 2)
        self.assertEqual(triples[0], ["cat", "is-a", "feline"])


    def test_constrain_b_vocabulary_filter(self):
        """Test that Task B filter correctly blocks hallucinated terms not in the sample's vocabulary."""
        sample = {
            "terms": ["new battery"],
            "types": ["energy storage"],
            "initial-primitive-ontology-triples": [["energy storage", "is-a", "component"]]
        }
        
        raw_triples = [
            ["new battery", "is-a", "energy storage"],      # Valid (both in vocab)
            ["hallucinated item", "is-a", "fake category"], # Invalid (neither in vocab)
            ["new battery", "is-a", "fake category"]        # Valid (at least subject is in vocab)
        ]
        
        filtered = constrain_b(raw_triples, sample)
        
        self.assertEqual(len(filtered), 2)
        self.assertTrue(["new battery", "is-a", "energy storage"] in filtered)
        self.assertTrue(["new battery", "is-a", "fake category"] in filtered)
        self.assertFalse(["hallucinated item", "is-a", "fake category"] in filtered)

if __name__ == '__main__':
    unittest.main()
