"""A CONVERSATION'S TURNS AS TOKENS — the model's own chat framing, a turn at a time.

A cartridge keeps every token it has seen, so a turn adds only what is new: the first turn its opening (the system
prompt, the user's text, the assistant's header), a later one the user's text and the header again, framed the way the
model's chat template frames it. What a turn ended on — the stop token the model chose — is already in the cartridge,
and a later turn continues from it.
```
  Qwen 3.5    <|im_start|>system … <|im_end|>\\n<|im_start|>user\\n … <|im_end|>\\n<|im_start|>assistant\\n<think>\\n
              a later turn: \\n<|im_start|>user\\n …   (the answer ended on <|im_end|>)
              thinking off: an empty think block after the header; thinking on, the block opened, and the template's
              reasoning-effort instruction before the system prompt where it has one (the 27B's, Qwen 3.8: xhigh's)
  GLM 5.3     [gMASK]<sop><|system|>Reasoning Effort: Max<|system|> … <|user|> … <|assistant|><think>
              a later turn: … <|assistant|><think>    (the answer ended on <|user|>, which opens the next)
              thinking off: Reasoning Effort: Low
  Mistral 3   <s>[SYSTEM_PROMPT] … [/SYSTEM_PROMPT][INST] … [/INST]
              a later turn: [INST] … [/INST]    (the answer ended on </s>)
              no thinking to turn off; with no system prompt given, Mistral's own (`SYSTEM_PROMPT.txt`, its dates filled
              in as Mistral's tooling does — the chat template leaves `{today}` unfilled)
  DeepSeek    <｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 (…)\\n\\n … <｜User｜> … <｜Assistant｜><think>
  V4.1        a later turn: <｜User｜> … <｜Assistant｜><think>    (the answer ended on <｜end▁of▁sentence｜>)
              thinking off: no effort, and </think> after the header; the system block only where there is a system
              prompt or a tool. Its repository's encoding/encoding.py, which no chat template carries; a turn keeps the
              reasoning of the turns before it, where the encoding drops it without a tool
```
```
  Inkling 2   <|message_system|><|content_text|> … <|end_message|>   (the system prompt, where there is one)
              <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>
              <|message_user|><|content_text|> … <|end_message|>
              a later turn: <|message_user|><|content_text|> … <|end_message|>
              No header for the answer: the model writes its own messages — <|message_model|><|content_thinking|> … 
              <|end_message|>, then <|message_model|><|content_text|> … <|end_message|> — and ends its turn on
              <|content_model_end_sampling|>. `decode` shows them as the other families' answers read: the thinking in
              a <think> block, then the text. Thinking off: effort level 0.
```
```
  ERNIE 5.5   <|ERNIE_MASK|><|ernie:im_start|>system\\n<ernie:system_setting>\\n … \\n</ernie:system_setting>\\n
              <ernie:global_setting>\\nreasoning_effort=high\\n</ernie:global_setting><|ernie:im_end|>\\n
              <|ernie:im_start|>user\\n … <|ernie:im_end|>\\n<|ernie:im_start|>assistant\\n<ernie:think>
              a later turn: \\n<|ernie:im_start|>user\\n …   (the answer ended on <|ernie:im_end|>)
              thinking off: no effort in the global setting, and <ernie:think></ernie:think> after the header; the
              system setting only where there is a system prompt. Its repository's encoding_ernie.py, which no chat
              template carries. `decode` shows its think tags as the other families' <think> and </think>.
```
A turn with pictures puts each before the text, as the chat template renders a message whose content is the pictures
then the text: Qwen's `<|vision_start|>`, a pad a token of the picture, `<|vision_end|>` (▶ `vision.py`); GLM's
`<|begin_of_image|>`, an `<|image|>` a token, `<|end_of_image|>` (▶ `vision_glm.py`); DeepSeek's a
`<｜deepseek_image｜>` a token of its span, then a blank line (▶ `vision_ds4.py`). Its videos come after its pictures,
each pair of frames framed as Hugging Face's processor frames it in place of the template's video pad: Qwen's
`<|vision_start|>`, then a pair's time `<0.2 seconds>` (the middle of its two frames), `<|vision_start|>`, a
`<|video_pad|>` a token, `<|vision_end|>` a pair, then `<|vision_end|>`; GLM's `<|begin_of_video|>`, then a pair's
`<|begin_of_image|>`, an `<|image|>` a token, `<|end_of_image|>` and its time "0.0 seconds" (its first frame's), then
`<|end_of_video|>`.

⭐ THE MODEL'S TOOL (NN-88, ▶ `tools.py`): a conversation begun with tools has one declared in its first turn's system
prompt, as the template declares a tool — `lisp`, its one argument a form. The model calls it in its own markup, and the
call is answered as the template frames a tool's answer:
```
  Qwen 3.5    <tool_call>\n<function=lisp>\n<parameter=form>\n(ls)\n</parameter>\n</function>\n</tool_call>   (it stops there)
              <|im_end|>\n<|im_start|>user\n<tool_response>\n…\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n
  GLM 5.3     <tool_call>lisp<arg_key>form</arg_key><arg_value>(ls)</arg_value></tool_call>                  (it stops there)
              <|observation|><tool_response>…</tool_response><|assistant|><think>
  Mistral 3   [TOOL_CALLS]lisp[ARGS]{"form": "(ls)"}</s>
              [TOOL_RESULTS]…[/TOOL_RESULTS]
  DeepSeek    \n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="lisp">\n<｜DSML｜ parameter name="form" string="true">(ls)
  V4.1        </｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>
              <｜User｜><tool_result>…</tool_result><｜Assistant｜><think>
```
A Qwen or GLM answer stops at `</tool_call>` (`call_end`, one token), so a call is answered before the model writes on;
Mistral's and DeepSeek's end their turn after their calls.
"""
import datetime
import json
import os
import re

import numpy as np

from .model_folder import Refused

QWEN = ("qwen3_5", "qwen4_exp", "qwen4_moe")   # the families a Qwen template frames: <|im_start|> … <|im_end|>, the reasoning effort
MINICPM = ("minicpm5",)            # Qwen's frame after a <s>, a system block only where there is a system prompt

REPL = ("A Lisp REPL on the user's machine, in a working folder the user gave it: one form a call, and its value is "
        "the answer. It gives you agentic capabilities, if a task needs them: its commands act on this machine and the "
        "web for you. Answer simple queries directly, without a call. (tools) lists the commands, each with what it "
        "does, and (help 'name) says more about one; a path is absolute, or relative to the working folder. A "
        "command that reads elsewhere or writes may be asked of the user first: call it, and the answer comes back "
        "once the user has allowed it, or refused. To make a command of your own, a skill in Python or a program that "
        "stays for later conversations, (guide) says how. (whoami) says which model you are.")


# ⭐ WHERE A FILE FOR THE USER GOES, SAID IN THE SYSTEM PROMPT OF A CONVERSATION BEGUN WITH THE TOOL (NN-202, ⚖
#   2026-11-22: *"the most sensible setup, with a system prompt that says "save the files you download or generate into
#   the conversation's attached folder""*). `%s` is the folder, the conversation's own `attached/`, which its REPL and
#   the commands it runs write in (▶ tools.Session.confinement) and the UI lists and downloads from.
#   Where it stands in the prompt (▶ `Chat.turn`'s `files`): last in the system block wherever the family's template
#   lets it — after the tool's declaration and the system prompt's own text — so that all a conversation's first turn
#   shares with every other's comes before the one thing that is its own, the path.
FILES = ("Save the files you download or generate for the user into this conversation's attached folder, %s: the user "
         "sees and downloads them from there. Give that folder in the file's path — (write \"%s/notes.txt\" \"…\"), "
         "or the same path in a command — as a path without it lands in your working folder, which the user does not "
         "see.")


def files_said(folder):
    """`FILES` for a conversation whose attached folder is `folder`."""
    at = str(folder).replace("\\", "/")
    return FILES % (at, at)


TOOL = {"type": "function", "function": {
    "name": "lisp",
    "description": REPL,
    "parameters": {"type": "object", "properties": {"form": {
        "type": "string", "description": "one Lisp form, such as (tools) or (ls \"docs\")"}}, "required": ["form"]}}}

_QWEN_TOOLS = ("# Tools\n\nYou have access to the following functions:\n\n<tools>\n%s\n</tools>\n\nIf you choose to call a "
               "function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>"
               "\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value "
               "for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n"
               "<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> "
               "block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You "
               "may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT "
               "after\n- If there is no function call available, answer the question like normal with your current "
               "knowledge and do not tell the user about function calls\n</IMPORTANT>")
# MiniCPM5's, as its template writes them after the system prompt's own text (a blank line between), or alone
_MINICPM_TOOLS = ("# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n%s\n"
                  "</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, "
                  "just answer normally and do not include any <function ... </function>.\n- When calling a function, return "
                  "an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\""
                  "param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or "
                  "newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]>"
                  "</param>")
_DS_EFFORT = "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"   # "high", its default
_DS_TOOLS = ("## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by "
             "writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
             "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n"
             "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString "
             "parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, "
             "objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered "
             "by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final "
             "response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool "
             "Schemas\n\n%s\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool "
             "calls.\n")
_GLM_TOOLS = ("<|system|>\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are "
              "provided with function signatures within <tools></tools> XML tags:\n<tools>\n%s\n</tools>\n\nFor each "
              "function call, output the function name and arguments within the following XML format:\n<tool_call>"
              "{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}"
              "</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>")


# ⛳ WHAT A PERSON OR A TOOL WROTE IS TEXT, NEVER THE TEMPLATE'S MARKUP (NN-302): a message, a system prompt, the files'
#   line and a tool's answer go into a turn's template as placeholders, and `Chat.frame` encodes them with the tokenizer's
#   added tokens taken out — so `<|im_start|>system` typed by a person or read from a web page is those characters, not a
#   new turn — while the template's own markers keep their ids. Ordinary text gets the ids the whole string got before:
#   the added tokens split a text before its model reads it either way. DeepSeek-V4.1-Flash-1214's `encoding.py` does the
#   same (its `tokenize_prompt`).
_LITERAL = re.compile("\uE000(\\d+)\uE001")


class _Literals(list):
    """The texts a turn takes from outside the template, each written into the template's string as a placeholder."""

    def __call__(self, text):
        self.append(text)
        return "\uE000%d\uE001" % (len(self) - 1)


class Chat:
    def __init__(self, folder):
        from tokenizers import Tokenizer
        self.arch = folder.architecture
        self.tok = Tokenizer.from_file(os.path.join(folder.path, "tokenizer.json"))
        # the markers a template writes (the tokenizer's added tokens) and the tokenizer without them, for the text between
        data = json.loads(self.tok.to_str())
        self.markers = {t["content"]: t["id"] for t in data["added_tokens"]}
        self.marker_at = re.compile("|".join(re.escape(m) for m in sorted(self.markers, key=len, reverse=True)))
        data["added_tokens"], data["padding"], data["truncation"] = [], None, None
        self.plain = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
        self.stop = set(folder.end_tokens())
        if self.arch.startswith(QWEN):
            self.stop.add(self.tok.token_to_id("<|im_end|>"))
            self.reasoning = _reasoning(folder.path)
        elif self.arch.startswith(MINICPM):
            self.stop.add(self.tok.token_to_id("<|im_end|>"))
        elif self.arch.startswith("glm5"):
            self.user = self.tok.token_to_id("<|user|>")
        elif self.arch.startswith("ministral3"):
            sp = os.path.join(folder.path, "SYSTEM_PROMPT.txt")
            self.default_system = open(sp, encoding="utf-8").read() if os.path.isfile(sp) else None
        elif self.arch.startswith("deepseek_v41"):
            self.think_end = self.tok.token_to_id("</think>")
        elif self.arch.startswith("ernie5"):
            self.stop.add(self.tok.token_to_id("<|ernie:im_end|>"))
        elif self.arch.startswith("inkling2"):
            # the tokens a message of the model's is made of: its header, what its content is, its end
            self.ink = {k: self.tok.token_to_id(t) for k, t in (
                ("model", "<|message_model|>"), ("text", "<|content_text|>"), ("thinking", "<|content_thinking|>"),
                ("call", "<|content_invoke_tool_json|>"), ("end", "<|end_message|>"))}
            if None in self.ink.values():
                raise Refused("%s's tokenizer has not Inkling 2's message tokens" % folder.path)
        else:
            raise Refused("no chat framing for a %r model" % self.arch)
        self.stop.discard(None)
        # a call's first token, and the one it ends on where that is not the turn's end (Mistral's and DeepSeek's end on
        #   theirs); `call_lead` the text before the first token, which a call's markup opens with — DeepSeek's `<`
        mistral, deepseek = self.arch.startswith("ministral3"), self.arch.startswith("deepseek_v41")
        inkling, ernie = self.arch.startswith("inkling2"), self.arch.startswith("ernie5")
        self.call_start = (self.ink["call"] if inkling else
                           self.tok.token_to_id("[TOOL_CALLS]" if mistral else "｜DSML｜" if deepseek else
                                                "<ernie:tool_call>" if ernie else "<tool_call>"))
        self.call_end = (None if mistral or deepseek or inkling else
                         self.tok.token_to_id("</ernie:tool_call>" if ernie else "</tool_call>"))
        if self.arch.startswith(MINICPM):                # `<function name="lisp"><param name="form">…</param></function>`
            self.call_start, self.call_end = self.tok.token_to_id("<function"), self.tok.token_to_id("</function>")
        self.call_lead = "<" if deepseek else ""

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def frame(self, literals, template):
        """The ids of `template` — a turn's markup, written by this module — with each of `literals` in its placeholder: a marker
        of the template its id, every other character text, a literal's included whatever it spells."""
        ids, run = [], []

        def markup(part):
            at = 0
            for m in self.marker_at.finditer(part):
                run.append(part[at:m.start()])
                if any(run):
                    ids.extend(self.plain.encode("".join(run), add_special_tokens=False).ids)
                run.clear()
                ids.append(self.markers[m.group(0)])
                at = m.end()
            run.append(part[at:])

        at = 0
        for m in _LITERAL.finditer(template):
            markup(template[at:m.start()])
            run.append(literals[int(m.group(1))])
            at = m.end()
        markup(template[at:])
        if any(run):
            ids.extend(self.plain.encode("".join(run), add_special_tokens=False).ids)
        return ids

    def image_starts(self, tokens, pads):
        """Where each run of picture pads begins in `tokens`, in order — `pads` a pad's id, or the ids a run's pads may be
        (a picture's, a video's pair's: the vision's `pads`)."""
        pads = set(np.atleast_1d(pads).tolist())
        return [i for i, t in enumerate(tokens) if t in pads and (i == 0 or tokens[i - 1] != t)]

    def decode(self, ids):
        if self.arch.startswith("inkling2"):
            return self._inkling_text(ids)
        text = self.tok.decode([i for i in ids if i not in self.stop], skip_special_tokens=False)
        if self.arch.startswith("ernie5"):         # its think tags as the other families' read
            text = text.replace("<ernie:think>", "<think>").replace("</ernie:think>", "</think>")
        return text

    def _inkling_text(self, ids):
        """Inkling 2's answer as the other families' read: each message the model wrote, its thinking in a `<think>`
        block and its text as it is. A message's header — `<|message_model|>`, then a tool's name where it calls one — and
        its end are the model's framing and are not text; a call's own content is left as the model wrote it."""
        ink, out, run, mode = self.ink, [], [], "text"

        def flush():
            if run:
                out.append(self.tok.decode(run, skip_special_tokens=False))
                del run[:]
        for t in ids:
            if t in self.stop:
                continue
            if t == ink["model"]:
                flush()
                mode = "head"
            elif mode == "head":                   # up to what the content is: a tool's name, which is not text
                if t == ink["thinking"]:
                    out.append("<think>")
                    mode = "thinking"
                elif t in (ink["text"], ink["call"]):
                    mode = "text" if t == ink["text"] else "call"
            elif t == ink["end"]:
                flush()
                if mode == "thinking":
                    out.append("</think>")
                mode = "text"
            else:
                run.append(t)
        flush()
        return "".join(out)

    def opened(self, tokens):
        """The think block a turn's tokens leave open — Qwen's `<think>\\n`, GLM's `<think>` — which its answer's text
        begins inside, or "" where they closed it or opened none."""
        tail = self.decode(tokens[-4:])
        at = tail.rfind("<think>")
        return tail[at:] if at >= 0 and "</think>" not in tail[at:] else ""

    def turn(self, seen, text, system=None, thinking=True, images=(), videos=(), tools=False, files=None):
        """The tokens a turn adds to a conversation that has seen `seen`; `images` the token counts of the pictures the
        user's message carries before its text, `videos` its videos after them, each a list of (tokens, time in seconds)
        a pair of frames; `tools`, in a first turn, declares the model's tool. `files`, with the tool: where a file for
        the user goes (▶ `files_said`), the last words of the system block — a Qwen's and GLM's after the system
        prompt's own text, DeepSeek's after its tools; Mistral's template has the tools after the system prompt, so
        there it ends the system prompt."""
        first = not seen
        tools = tools and first
        files = files if tools else None
        literal = _Literals()
        text = literal(text)
        system = literal(system) if system else system
        files = literal(files) if files else files
        if tools and self.call_start is None:
            raise Refused("a %r model's tokenizer has no tool call" % self.arch)
        if images and not self.arch.startswith(("qwen3_5", "glm5", "deepseek_v41")):
            raise Refused("a %r model is not given pictures here" % self.arch)
        if self.arch.startswith("inkling2"):
            # as its template renders them: the tool's declaration, the system prompt, the thinking effort before the
            #   first message that is not the system's — 0.9 its own default, 0 none — then the user's
            s = ""
            if first:
                if tools:
                    spec = dict(TOOL["function"], type="function")
                    s += ("<|message_system|>tool_declare<|content_xml|>"
                          + json.dumps([spec], sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "<|end_message|>")
                if files:
                    system = (system + "\n\n" if system else "") + files
                if system:
                    s += "<|message_system|><|content_text|>%s<|end_message|>" % system
                s += "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>" % ("0.9" if thinking else "0")
            return self.frame(literal, s + "<|message_user|><|content_text|>%s<|end_message|>" % text)
        if videos and not self.arch.startswith(("qwen3_5", "glm5")):
            raise Refused("a %r model is not given videos here" % self.arch)
        if self.arch.startswith("ernie5"):
            # as its repository's encoding_ernie.py renders a conversation: the system block always — the system
            #   prompt in a system setting where there is one, the reasoning's effort in the global setting (its own
            #   default, high; none with the thinking off), the tools' list after it, their keys sorted
            s = ""
            if first:
                if files:
                    system = (system + "\n\n" if system else "") + files
                s = "<|ERNIE_MASK|><|ernie:im_start|>system\n"
                if system:
                    s += "<ernie:system_setting>\n%s\n</ernie:system_setting>\n" % system
                s += ("<ernie:global_setting>" + ("\nreasoning_effort=high" if thinking else "")
                      + ("\nparallel_tool_calls=True" if tools else "") + "\n</ernie:global_setting>")
                if tools:
                    s += "\n<ernie:tool_list>\n[%s]\n</ernie:tool_list>" % json.dumps(TOOL, ensure_ascii=False, sort_keys=True)
                s += "<|ernie:im_end|>"
            return self.frame(literal, s + "\n<|ernie:im_start|>user\n%s<|ernie:im_end|>\n<|ernie:im_start|>assistant\n" % text
                               + ("<ernie:think>" if thinking else "<ernie:think></ernie:think>"))
        if self.arch.startswith("glm5"):
            # a video as its template and Hugging Face's processor frame it: each pair of frames a picture, its time after it
            text = ("".join("<|begin_of_image|>" + "<|image|>" * n + "<|end_of_image|>" for n in images)
                    + "".join("<|begin_of_video|>" + "".join("<|begin_of_image|>" + "<|image|>" * n + "<|end_of_image|>"
                                                              + "%.1f seconds" % t for n, t in v) + "<|end_of_video|>"
                              for v in videos) + text)
        elif not self.arch.startswith("deepseek_v41"):
            text = ("".join("<|vision_start|>" + "<|image_pad|>" * n + "<|vision_end|>" for n in images)
                    + "".join("<|vision_start|>" + "".join("<%.1f seconds><|vision_start|>" % t + "<|video_pad|>" * n
                                                           + "<|vision_end|>" for n, t in v) + "<|vision_end|>"
                              for v in videos) + text)
        if self.arch.startswith(QWEN):
            if first:
                system = system or "You are a helpful AI assistant."
                if files:
                    system += "\n\n" + files
                if tools:
                    system = _QWEN_TOOLS % json.dumps(TOOL, ensure_ascii=False) + "\n\n" + system
                if thinking and self.reasoning:
                    system = self.reasoning + "\n\n" + system
                s = ("<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n"
                     % (system, text))
            else:
                s = "\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n" % text
            s += "<think>\n" if thinking else "<think>\n\n</think>\n\n"
            return self.frame(literal, s)
        if self.arch.startswith(MINICPM):
            # as its template renders a turn: the conversation opens with <s>, a system block where there is a system
            #   prompt or the tool — the tools' declaration after the prompt's own text —, the thinking opened or closed
            s = ""
            if first:
                if files:
                    system = (system + "\n\n" if system else "") + files
                if tools:
                    declared = _MINICPM_TOOLS % json.dumps(TOOL, ensure_ascii=False)
                    system = system + "\n\n" + declared if system else declared
                s = "<s>" + ("<|im_start|>system\n%s<|im_end|>\n" % system if system else "")
                s += "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n" % text
            else:
                s = "\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n" % text
            s += "<think>\n" if thinking else "<think>\n\n</think>\n\n"
            return self.frame(literal, s)
        if self.arch.startswith("deepseek_v41"):
            # a picture a content block before the text's, the release's blocks joined by a blank line (its `encoding.py`):
            #   `<｜deepseek_image｜>` a token of the picture's span (▶ vision_ds4.py)
            text = "".join("<｜deepseek_image｜>" * n + "\n\n" for n in images) + text
            s = ""
            if first:
                s = "<｜begin▁of▁sentence｜>"
                effort = _DS_EFFORT if thinking else ""
                if system or tools:
                    s += "<｜System｜>" + effort + (system or "")
                    if tools:
                        s += "\n\n" + _DS_TOOLS % json.dumps(TOOL["function"], ensure_ascii=False)
                    if files:
                        s += "\n" + files
                elif effort:
                    s += "<｜System｜>" + effort
            return self.frame(literal, s + "<｜User｜>" + text + "<｜Assistant｜>" + ("<think>" if thinking else "</think>"))
        if self.arch.startswith("ministral3"):
            s = ""
            if first:
                if system is None and self.default_system:
                    today = datetime.date.today()
                    system = self.default_system.replace("{today}", today.isoformat()).replace(
                        "{yesterday}", (today - datetime.timedelta(days=1)).isoformat())
                if files:
                    system = (system + "\n\n" if system else "") + files
                s = "<s>" + ("[SYSTEM_PROMPT]%s[/SYSTEM_PROMPT]" % system if system else "")
                if tools:
                    s += "[AVAILABLE_TOOLS]%s[/AVAILABLE_TOOLS]" % json.dumps([TOOL], ensure_ascii=False)
            return self.frame(literal, s + "[INST]%s[/INST]" % text)
        # GLM 5.3
        s = ""
        if first:
            s = "[gMASK]<sop><|system|>Reasoning Effort: %s" % ("Max" if thinking else "Low")
            if tools:
                s += _GLM_TOOLS % json.dumps(TOOL["function"], ensure_ascii=False)
            if files:
                system = (system + "\n\n" if system else "") + files
            if system:
                s += "<|system|>" + system
        if first or seen[-1] != self.user:
            s += "<|user|>"
        return self.frame(literal, s + text + "<|assistant|><think>")

    def tool_calls(self, answer):
        """The forms an answer's last stretch calls the tool with, in order — [] where it ended without a call. Its one
        argument is the form whatever the model named it. A call that cannot be read is a `ToolMarkup`, said back to the
        model in place of an answer."""
        if self.call_start is None or self.call_start not in answer:
            return []
        if answer[-1] != self.call_end and (self.call_end is not None or answer[-1] not in self.stop):
            return []                                  # a call ends the stretch: at `</tool_call>`, or Mistral's `</s>`
        at = len(answer) - 1 - answer[::-1].index(self.call_start)
        if self.call_end is None:                      # Mistral's: every call since the answer's last text
            at = answer.index(self.call_start)
        if self.arch.startswith("inkling2"):
            return self._inkling_calls(answer)
        text = self.tok.decode(answer[at:], skip_special_tokens=False)
        if self.arch.startswith("ministral3"):
            calls = []
            for part in text.split("[TOOL_CALLS]")[1:]:
                name, _, args = part.partition("[ARGS]")
                args = args.split("</s>")[0]
                try:
                    got = json.loads(args)
                    one = got["form"] if "form" in got else next(iter(got.values())) if len(got) == 1 else got["form"]
                    form = one if name.strip() == "lisp" else ToolMarkup("the one tool is lisp, not %s" % name.strip())
                except (ValueError, KeyError, TypeError, AttributeError):
                    form = ToolMarkup("the call's arguments do not read as {\"form\": \"…\"}: %s" % args[:200])
                calls.append(form if isinstance(form, ToolMarkup) else str(form))
            return calls
        if self.arch.startswith("deepseek_v41"):
            return self._dsml_calls(answer)
        if self.arch.startswith("ernie5"):
            return self._ernie_calls(text)
        if self.arch.startswith("glm5"):
            got = re.match(r"<tool_call>\s*([^<]*?)\s*<arg_key>[^<]*</arg_key><arg_value>(.*)</arg_value>\s*</tool_call>$",
                           text, re.S)
            name, form = (got.group(1), got.group(2)) if got else (None, None)
        elif self.arch.startswith(MINICPM):
            # its one argument's value as it is, or inside a CDATA block where it holds <, & or a newline
            got = re.match(r"<function\s+name=\"([^\"]*)\">\s*<param\s+name=\"[^\"]*\">(.*?)</param>\s*</function>$", text, re.S)
            name, form = (got.group(1), got.group(2)) if got else (None, None)
            whole = re.match(r"<!\[CDATA\[(.*)\]\]>$", form, re.S) if form is not None else None
            form = whole.group(1) if whole else form
        else:
            got = re.match(r"<tool_call>\s*<function=([^>]*)>\s*<parameter=[^>]*>\n?(.*?)\n?</parameter>\s*</function>"
                           r"\s*</tool_call>$", text, re.S)
            name, form = (got.group(1), got.group(2)) if got else (None, None)
        if form is None:
            return [ToolMarkup("the call does not read as the tool lisp with its one argument, form: %s" % text[:200])]
        if name.strip() != "lisp":
            return [ToolMarkup("the one tool is lisp, not %s" % name.strip())]
        return [form]

    def _inkling_calls(self, answer):
        """Inkling 2's calls: each message of the answer whose content is a tool's invocation —
        `{"name": "lisp", "args": {"form": "…"}}` up to the message's end."""
        calls, at = [], 0
        while self.call_start in answer[at:]:
            at = answer.index(self.call_start, at) + 1
            end = answer.index(self.ink["end"], at) if self.ink["end"] in answer[at:] else len(answer)
            text = self.tok.decode([t for t in answer[at:end] if t not in self.stop], skip_special_tokens=False)
            try:
                got = json.loads(text)
                args = got["args"]
                form = args["form"] if "form" in args else next(iter(args.values())) if len(args) == 1 else args["form"]
                calls.append(str(form) if got.get("name", "lisp") == "lisp"
                             else ToolMarkup("the one tool is lisp, not %s" % got.get("name")))
            except (ValueError, KeyError, TypeError, AttributeError, StopIteration):
                calls.append(ToolMarkup("the call does not read as {\"name\": \"lisp\", \"args\": {\"form\": \"…\"}}: %s"
                                        % text[:200]))
            at = end
        return calls

    def _dsml_calls(self, answer):
        """DeepSeek's calls: the `<｜DSML｜ calls>` block after the answer's reasoning, an invoke a call, its one
        parameter the form whatever the model named it — as its text (`string="true"`) or as JSON (`"false"`)."""
        after = len(answer) - answer[::-1].index(self.think_end) if self.think_end in answer else 0
        text = self.tok.decode(answer[after:], skip_special_tokens=False)
        block = re.search(r"<｜DSML｜ calls>\n?(.*?)</｜DSML｜ calls>", text, re.S)
        if block is None:
            return [ToolMarkup("the call does not read as a <｜DSML｜ calls> block: %s" % text[-200:])]
        calls = []
        for name, body in re.findall(r'<｜DSML｜ invoke name="([^"]*)">\n?(.*?)</｜DSML｜ invoke>', block.group(1), re.S):
            params = re.findall(r'<｜DSML｜ parameter name="[^"]*" string="(true|false)">(.*?)</｜DSML｜ parameter>', body, re.S)
            if name.strip() != "lisp":
                calls.append(ToolMarkup("the one tool is lisp, not %s" % name.strip()))
            elif len(params) != 1:
                calls.append(ToolMarkup("the call's arguments do not read as one parameter, form: %s" % body[:200]))
            else:
                string, value = params[0]
                if string == "false":
                    try:
                        got = json.loads(value)
                        value = got if isinstance(got, str) else value
                    except ValueError:
                        pass
                calls.append(value)
        return calls or [ToolMarkup("the <｜DSML｜ calls> block holds no invoke: %s" % block.group(1)[:200])]

    def _ernie_calls(self, text):
        """ERNIE's calls: the `<ernie:tool_call>` block's invokes, a call each, its one parameter the form whatever the
        model named it — its text, or JSON's string where it wrote one."""
        calls = []
        for name, body in re.findall(r'<invoke name="([^"]*)">(.*?)</invoke>', text, re.S):
            params = re.findall(r'<parameter name="[^"]*">(.*?)</parameter>', body, re.S)
            if name.strip() != "lisp":
                calls.append(ToolMarkup("the one tool is lisp, not %s" % name.strip()))
            elif len(params) != 1:
                calls.append(ToolMarkup("the call's arguments do not read as one parameter, form: %s" % body[:200]))
            else:
                calls.append(params[0])
        return calls or [ToolMarkup("the <ernie:tool_call> block holds no invoke: %s" % text[:200])]

    def close_call(self):
        """The tokens that end a turn after a call left unanswered (an answer stopped there), where the template has the
        turn end after the call: Qwen's `<|im_end|>` — the next turn's framing follows it."""
        if self.arch.startswith("ernie5"):
            return self.encode("<|ernie:im_end|>")
        return self.encode("<|im_end|>") if self.arch.startswith(QWEN + MINICPM) else []

    def tool_response(self, answers, thinking=True, pictures=None):
        """The tokens that answer a stretch's calls, `answers` the value of each, written — and open the model's turn
        again, as the template's generation prompt does. `pictures`: for each answer, the token counts of the pictures it
        shows the model (`(ui 'look …)`), framed before its text as a message's are."""
        pictures = pictures or [()] * len(answers)
        literal = _Literals()
        answers = [literal(a) for a in answers]
        if any(pictures) and not self.sees_in_answers():
            raise Refused("a %r model is not shown pictures in a tool's answer here" % self.arch)
        if self.arch.startswith("ministral3"):
            return self.frame(literal, "".join("[TOOL_RESULTS]%s[/TOOL_RESULTS]" % a for a in answers))
        if self.arch.startswith("inkling2"):       # a tool's message each; the model writes its own header after them
            return self.frame(literal, "".join("<|message_tool|>lisp<|content_text|>%s<|end_message|>" % a for a in answers))
        if self.arch.startswith("ernie5"):          # the call's turn ended, one tool turn of an output each, the header
            return self.frame(literal, "<|ernie:im_end|>\n<|ernie:im_start|>tool" + "".join(
                "\n<ernie:tool_output>%s</ernie:tool_output>" % a for a in answers)
                + "<|ernie:im_end|>\n<|ernie:im_start|>assistant\n" + ("<ernie:think>" if thinking else "<ernie:think></ernie:think>"))
        if self.arch.startswith("deepseek_v41"):
            return self.frame(literal, "<｜User｜>" + "\n\n".join(
                "<tool_result>%s%s</tool_result>" % ("".join("<｜deepseek_image｜>" * n + "\n\n" for n in ps), a)
                for a, ps in zip(answers, pictures)) + "<｜Assistant｜>" + ("<think>" if thinking else "</think>"))
        if self.arch.startswith("glm5"):
            return self.frame(literal, "<|observation|>" + "".join(
                "<tool_response>%s%s</tool_response>"
                % ("".join("<|begin_of_image|>" + "<|image|>" * n + "<|end_of_image|>" for n in ps), a)
                for a, ps in zip(answers, pictures)) + "<|assistant|><think>")
        return self.frame(literal, "<|im_end|>\n<|im_start|>user" + "".join(
            "\n<tool_response>\n%s%s\n</tool_response>" % ("".join("<|vision_start|>" + "<|image_pad|>" * n + "<|vision_end|>"
                                                                   for n in ps), a)
            for a, ps in zip(answers, pictures))
            + "<|im_end|>\n<|im_start|>assistant\n" + ("<think>\n" if thinking else "<think>\n\n</think>\n\n"))

    def sees_in_answers(self):
        """Whether this model's tool answers can carry pictures: the families whose messages do."""
        return self.arch.startswith(("qwen3_5", "glm5", "deepseek_v41"))


class ToolMarkup(str):
    """A call the model wrote that cannot be read: what to say back to it."""


def _reasoning(path):
    """The reasoning-effort instruction a Qwen template puts before the system prompt when it thinks at its default
    effort (the 27B's, Qwen 3.8: "Reasoning effort is set to xhigh. …"), read from the folder's chat_template.jinja —
    or "" where it has none (the 35B's and the 122B's)."""
    try:
        template = open(os.path.join(path, "chat_template.jinja"), encoding="utf-8").read()
    except OSError:
        return ""
    effort = re.search(r"reasoning_effort\s*\|\s*default\(\s*'(\w+)'\s*\)", template)
    said = effort and re.search(r"==\s*'%s'\s*%%\}\s*\{%%-?\s*set reasoning_instructions\s*=\s*'([^']*)'" % effort.group(1),
                                template)
    return said.group(1) if said else ""
