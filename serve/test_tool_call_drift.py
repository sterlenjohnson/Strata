"""The reported tool-call shape, end to end through the server's HTTP path.

The model wrote the template's own form but closed the call with the wrapper's tag where the
template's `</function>` belongs.  The parameters were complete, so the call is a call - but the
server's walk had no follower it accepted for the last parameter's close, so the block came back
as *reasoning*, `finish_reason` was "stop", and the client had no `tool_calls` at all: an agent
that dispatches on them had nothing to dispatch and the turn ended.

These tests drive the whole path (MockEngine -> Service -> HTTP), because the parser's own
behaviour is not what a client sees: the server streams the tools, and a half-written call is
dropped rather than returned as text.
"""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from serve.frontend import ChatTemplate                      # noqa: E402
from serve.server import MockEngine, Service, serve          # noqa: E402
from serve.test_server import CTX, ROOT, ThinkTokenizer      # noqa: E402

DRIFTED = ("<tool_call>\n<function=shell>\n<parameter=cmd>\nls\n</parameter>\n</tool_call>")
TEMPLATE = ("<tool_call>\n<function=shell>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call>")

TOOLS = [{"type": "function", "function": {"name": "shell", "description": "run a command",
                                           "parameters": {"type": "object",
                                                          "properties": {"cmd": {"type": "string"}},
                                                          "required": ["cmd"]}}}]


class DriftedTerminatorAtTheServer(unittest.TestCase):
    def post(self, script, recover):
        tok = ThinkTokenizer()
        svc = Service(MockEngine(tok, script, max_context=CTX), tok,
                      ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.tool_call_recovery = recover
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            body = {"model": "m", "messages": [{"role": "user", "content": "run ls"}], "tools": TOOLS}
            req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_the_drifted_call_is_the_call(self):
        d = self.post(DRIFTED, True)
        choice = d["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual([(t["function"]["name"], t["function"]["arguments"]) for t in choice["message"]["tool_calls"]],
                         [("shell", '{"cmd": "ls"}')])

    def test_without_the_recovery_the_call_is_still_read(self):
        # 0.2.13 (#4427): the wrapper's own tag closes the last parameter's value whatever the recovery setting is,
        # so the conservative path reads this call too - the setting only adds the forms next to the template's.
        d = self.post(DRIFTED, False)
        choice = d["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual([(t["function"]["name"], t["function"]["arguments"]) for t in choice["message"]["tool_calls"]],
                         [("shell", '{"cmd": "ls"}')])

    def test_the_template_form_is_unchanged(self):
        for recover in (False, True):
            with self.subTest(recover=recover):
                d = self.post(TEMPLATE, recover)
                choice = d["choices"][0]
                self.assertEqual(choice["finish_reason"], "tool_calls")
                self.assertEqual([(t["function"]["name"], t["function"]["arguments"])
                                  for t in choice["message"]["tool_calls"]],
                                 [("shell", '{"cmd": "ls"}')])


if __name__ == "__main__":
    unittest.main()
