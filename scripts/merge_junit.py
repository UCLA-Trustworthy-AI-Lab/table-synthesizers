#!/usr/bin/env python3
"""Merge the JUnit reports of the parallel parts of one CI stage into one report (#184).

A lost part is an error, and gives no report: docs/MODEL_STATUS.md would show "pass" for fewer tests.

Usage: python scripts/merge_junit.py OUTPUT.xml PART.xml [PART.xml ...]
"""

import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter


def merge(output, parts):
    if not parts:
        sys.exit("No parts to merge")
    lost = [str(path) for path in parts if not os.path.isfile(path)]
    if lost:
        sys.exit(f"No test report from: {', '.join(lost)}")
    merged = ET.Element("testsuites")
    for path in parts:
        root = ET.parse(path).getroot()
        merged.extend([root] if root.tag == "testsuite" else root.findall("testsuite"))
    names = Counter((case.get("classname"), case.get("name")) for case in merged.iter("testcase"))
    twice = [f"{classname}::{name}" for (classname, name), count in names.items() if count > 1]
    if twice:
        sys.exit(f"Tests in more than one report: {', '.join(twice[:10])}")
    ET.ElementTree(merged).write(output, encoding="utf-8", xml_declaration=True)
    print(f"{output}: {len(names)} tests from {len(parts)} reports")


if __name__ == "__main__":
    merge(sys.argv[1], sys.argv[2:])
