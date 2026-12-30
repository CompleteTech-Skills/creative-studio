"""Adversarial tests for bounded WebM container identity parsing."""
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import silent_video as video


def ebml_size(value, width=1):
    return (1 << (7 * width)) | value


def element(identifier, payload, *, size_width=1):
    return identifier + ebml_size(len(payload), size_width).to_bytes(size_width, 'big') + payload


def header(payload, *, declared_size=None, size_width=1):
    length = len(payload) if declared_size is None else declared_size
    return b'\x1a\x45\xdf\xa3' + ebml_size(length, size_width).to_bytes(size_width, 'big') + payload


class ObservedStream(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.read_requests = []

    def read(self, length=-1):
        self.read_requests.append(length)
        return super().read(length)


class WebmEbmlBoundaryTests(unittest.TestCase):
    def assert_rejected(self, data):
        stream = ObservedStream(data)
        try:
            self.assertFalse(video._webm_file_matches(stream, len(data)))
        except ValueError as exc:
            self.assertRegex(str(exc), 'encoded container mismatch')
        self.assertTrue(stream.read_requests)
        self.assertTrue(all(length >= 0 for length in stream.read_requests))
        self.assertLessEqual(sum(stream.read_requests), video.MAX_CONTAINER_HEADER_BYTES)

    def test_valid_doctype_follows_bounded_unrelated_element_at_parent_boundary(self):
        bounded = element(b'\xec', b'padding')
        doctype = element(b'\x42\x82', b'webm')
        data = header(bounded + doctype)
        stream = ObservedStream(data)

        self.assertTrue(video._webm_file_matches(stream, len(data)))
        self.assertLessEqual(sum(stream.read_requests), video.MAX_CONTAINER_HEADER_BYTES)
        self.assertTrue(all(length >= 0 for length in stream.read_requests))

    def test_element_payload_one_byte_beyond_parent_is_rejected(self):
        # The element declares two payload bytes, while the enclosing EBML
        # header ends after only one of them.
        bounded = element(b'\x42\x82', b'webm') + b'\xec\x82xy'
        data = header(bounded, declared_size=len(bounded) - 1)

        self.assert_rejected(data)

    def test_truncated_header_and_element_size_encodings_are_rejected(self):
        cases = (
            b'\x1a\x45\xdf\xa3\x40',  # two-byte header size with one byte present
            header(b'\xec\x40'),  # two-byte element size with one byte present
        )
        for data in cases:
            with self.subTest(data=data):
                self.assert_rejected(data)


if __name__ == '__main__':
    unittest.main()
