"""Wrapped-call precheck parity against the original structural walk."""
import itertools
import random
import unittest
from unittest.mock import patch

from serve import frontend


class ReferenceParser(frontend.OutputParser):
    def _wrapped_call_end(self):
        return frontend.call_end(self.buf, wrapper=self.recover)


def events_without_ids(events):
    return [(e.kind, e.text, (e.call.name, e.call.arguments) if e.call else None) for e in events]


class CallScanTests(unittest.TestCase):
    def test_chunk_boundaries_literal_tags_multiple_calls_and_recovery(self):
        def call(value):
            return "<tool_call><function=write><parameter=text>" + value + "</parameter></function></tool_call>"
        bodies = [call("ordinary"), call("literal </tool_call> text </function> here"),
                  call("literal </parameter> prose"), call("a") + call("b"),
                  call("unfinished")[:-5], call("incomplete </tool_call> prose")[:-30],
                  "<tool_call><function=write></function></tool_call>",
                  "<function=write><parameter=text>bare</parameter></function>",
                  "<tool_call><function=write><parameter=text>a</parameter></function>"
                  "<parameter=write><parameter=text>b</parameter></function></tool_call>"]
        tools = [{"name": "write", "parameters": {"properties": {"text": {"type": "string"}}}}]
        rng = random.Random(1030)
        for text, stream, recover in itertools.product(bodies, (False, True), (False, True)):
            # Every fixed chunk width, plus random partitions; compare after EACH feed.
            for width in range(1, 16):
                a = frontend.OutputParser(thinking=False, tools=tools, stream_tools=stream, recover=recover)
                b = ReferenceParser(thinking=False, tools=tools, stream_tools=stream, recover=recover)
                pos = 0
                while pos < len(text):
                    end = pos + (rng.randint(1, 20) if width == 15 else width)
                    delta = text[pos:end]
                    self.assertEqual(events_without_ids(a.feed(delta)), events_without_ids(b.feed(delta)))
                    pos = end
                self.assertEqual(events_without_ids(a.finish()), events_without_ids(b.finish()))

    def test_no_structural_rescans_until_closer_and_reset_for_next_call(self):
        parser = frontend.OutputParser(thinking=False)
        with patch.object(frontend, "call_end", wraps=frontend.call_end) as walk:
            for _ in range(2):
                parser.feed("<tool_call><function=write><parameter=text>")
                before = walk.call_count
                for _ in range(100):
                    parser.feed("abcdefgh")
                self.assertEqual(walk.call_count, before)
                for char in "</parameter></function></tool_call>":
                    parser.feed(char)
                self.assertEqual(walk.call_count, before + 1)
                self.assertEqual(parser._call_end_checked, 0)


class WrapperClosesTheCall(unittest.TestCase):
    """The model closed the call with the wrapper's own tag instead of `</function>`.

    The template says a call ends with `</function>` and the wrapper with `</tool_call>`.  A model
    that writes the wrapper's tag where the function's belongs leaves the call open: the walk
    never finishes, the whole block came back as text, and a client had nothing to dispatch.
    """
    TOOLS = [{"name": "write", "parameters": {"properties": {"text": {"type": "string"}}}}]

    def call(self, closer):
        return (frontend.CALL_START + "\n" + frontend.FUNC_START + "write>\n"
                + frontend.PARAM_START + "text>\nhello\n" + frontend.PARAM_END + closer)

    def parse(self, text, recover):
        parser = frontend.OutputParser(thinking=False, tools=self.TOOLS, recover=recover)
        events = parser.feed(text) + parser.finish()
        calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
        content = "".join(e.text for e in events if e.kind == "content").strip()
        return calls, content, parser.unread

    def test_the_wrapper_closes_a_call_without_a_function_end(self):
        # With the recovery on, the call is the call: the model closed it with the wrapper's own tag.
        text = self.call(frontend.CALL_END)
        calls, content, unread = self.parse(text, True)
        self.assertEqual(calls, [("write", {"text": "hello"})])
        self.assertEqual(content, "")

    def test_without_the_recovery_the_block_comes_back_as_text_and_is_counted(self):
        # The default is the conservative rule, so the block is not a call - but it is counted, so the
        # engine says so instead of failing silently.
        text = self.call(frontend.CALL_END)
        calls, content, unread = self.parse(text, False)
        self.assertEqual(calls, [])
        self.assertIn("hello", content)
        self.assertEqual(unread, 1)

    def test_the_template_form_still_reads(self):
        text = self.call(frontend.FUNC_END + frontend.CALL_END)
        for recover in (False, True):
            with self.subTest(recover=recover):
                calls, content, _ = self.parse(text, recover)
                self.assertEqual(calls, [("write", {"text": "hello"})])
                self.assertEqual(content, "")

    def test_a_value_that_documents_the_tags_is_kept_whole(self):
        # #210: a value that contains </parameter> and </tool_call> is one value, not two calls.
        value = ("Close each value with </parameter> and the call with </function></tool_call>.\n"
                 "<parameter=x>\nnot a parameter\n</parameter>\nend")
        text = (frontend.CALL_START + "\n" + frontend.FUNC_START + "write>\n"
                + frontend.PARAM_START + "text>\n" + value + "\n" + frontend.PARAM_END
                + frontend.FUNC_END + "\n" + frontend.CALL_END)
        for recover in (False, True):
            with self.subTest(recover=recover):
                calls, content, _ = self.parse(text, recover)
                self.assertEqual(calls, [("write", {"text": value})])
                self.assertEqual(content, "")


if __name__ == "__main__":
    unittest.main()
