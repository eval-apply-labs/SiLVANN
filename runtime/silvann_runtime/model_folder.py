"""A MODEL FOLDER — a packed bundle, the model's own files beside it, and the LoRAs made for it.

```
  FOLDER/pack.json              the bundle's manifest: format, rotation, codec, policy, where it came from
  FOLDER/global.pkl · layers/   the weights
  FOLDER/config.json · tokenizer.json · chat_template.jinja · generation_config.json …   what the model is
  FOLDER/loras/NAME/            an adapter merged into the matrices it adapts (`nn_lora_overlay.py`), or a rank-1 mask the
                                verbs apply beside them (`nn_rank1_mask.py`)
```
The folder answers what the runtime needs before it touches a card: the architecture and its sizes, the tokenizer,
which LoRAs exist, and the IDENTITY a conversation records, so a conversation saved on one model is refused by
another.
"""
import hashlib
import json
import os
import re
import sys

_PY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PY not in sys.path:
    sys.path.insert(0, _PY)
import nn_load_bundle as NL                                         # noqa: E402
from .version import RELEASE, parse                                 # noqa: E402


class Refused(Exception):
    pass


class NoRoom(Refused):
    """A setup this machine has no room for — a cache of experts its RAM leaves too small — not a wrong one: autotune's
    search tries the next setup (▶ autotune.py `boots`), where a wrong option is said at once."""


# ⭐ THE WORDS A PUBLISHED PROGRAM CAN NAME THAT THIS ENGINE DOES NOT HAVE, each with the word that does its work. A pack's
#   lisp/ travels with the pack, so a pack downloaded for an older release keeps that release's program; one that names
#   such a word is refused at the boot with how to fetch the pack's own again, where it would otherwise stop at its
#   first token on a word the evaluator does not know. A program that defines the word itself (a `defun` of it) answers
#   it, and boots.
RETIRED_WORDS = {"sys__compute": "(sys__scheduler__add cu names program [answer]), its value by (sys__answer__wait answer)",
                 "sys__completed": "(sys__answer__ready answer), which answers #t once the answer is filled",
                 "sys__wait": "(sys__answer__wait answer) — what an asked computation came to, read from its answer — "
                              "or (sys__worker__wait_idle worker), a worker waited for until it is idle,"}
# ⭐ AND THE NAMES SYS'S VERBS HAD BEFORE v2.0.0 (NN-244, ⚖ 2026-12-04 *"i do not want to maintain a compatibility layer for
#   any longer than strictly necessary and the lisp program versioned was a good save for this scenario"*): the same
#   verbs, renamed — a pack's lisp/ for a v1 release names them, and v2.0.0's is fetched in its place.
RETIRED_WORDS.update({old: "%s, its name from v2.0.0" % new for old, new in (
    ("sys__clone", "sys__list__clone"), ("sys__add_bindings", "sys__bindings__add"),
    ("sys__remove_bindings", "sys__bindings__remove"), ("sys__result", "sys__answer__ready"),
    ("sys__wait_for_result", "sys__answer__wait"), ("sys__wait_for_device", "sys__worker__wait_idle"),
    ("sys__worker", "sys__worker__id"), ("sys__type", "sys__object__type"), ("sys__create", "sys__object__create"))})
# ⭐ AND nn's TWO RENAMED WITH THE VECTORS (⚖ 2026-12-05 *"we rename it now"*): the same doors, their operands vectors
RETIRED_WORDS.update({"nn__rmsnorm__apply": "(nn__vector__rmsnorm values weight epsilon out), over vectors, from v2.0.0",
                      "nn__argmax__find": "(nn__result__argmax values out), over a vector, from v2.0.0"})
# ⭐ AND THE REST v2.0.0 RENAMED (NN-244, the nn overview of 12-05 and 12-06): sys's arithmetic in whole words, the
#   pinned RAM pad, the expert cache become the element cache, the SwiGLU chains named as their operations, the n-gram memory
#   one object, and KDA and the hyper-connection attention's methods.
RETIRED_WORDS.update({old: "%s, its name from v2.0.0" % new for old, new in (
    ("sys__sub", "sys__subtract"), ("sys__int__sub", "sys__int__subtract"), ("sys__float__sub", "sys__float__subtract"),
    ("sys__mul", "sys__multiply"), ("sys__int__mul", "sys__int__multiply"), ("sys__float__mul", "sys__float__multiply"),
    ("sys__less", "sys__less_than"), ("sys__int__less", "sys__int__less_than"),
    ("sys__float__less", "sys__float__less_than"),
    ("sys__pad__open", "sys__pinned_ram_pad__open"), ("sys__pad__move", "sys__pinned_ram_pad__move"),
    ("sys__pad__close", "sys__pinned_ram_pad__close"),
    ("nn__expert__assign", "nn__element_cache__assign_address"), ("nn__expert__handed", "nn__element_cache__pending"),
    ("nn__expert__layer", "nn__element_cache__layer_create"), ("nn__expert__lend", "nn__element_cache__borrow"),
    ("nn__expert__lent", "nn__element_cache__borrowed_in_use"), ("nn__expert__plane", "nn__element_cache__view"),
    ("nn__expert__prefetch", "nn__element_cache__prefetch"), ("nn__expert__request", "nn__element_cache__request"),
    ("nn__expert__reserve", "nn__element_cache__reserve"), ("nn__expert__revoke", "nn__element_cache__revoke"),
    ("nn__expert__settle", "nn__element_cache__settle"), ("nn__expert__register", "nn__expert_tier__register"),
    ("nn__swiglu__clamped", "nn__vector__clamp_silu_multiply"),
    ("nn__swiglu__softcapped", "nn__vector__softcap_silu_multiply"),
    ("nn__rmsnorm__apply_fp32", "nn__vector__rmsnorm_fp32_fp16_fp16"), ("nn__ngram__rows", "nn__matrix__engram_lookup"),
    ("nn__kda__step", "nn__vector__attention_kimi_delta_step"), ("nn__hyper__pre", "nn__vector__attention_hyper_connection_pre"),
    ("nn__hyper__pre_fp32", "nn__vector__attention_hyper_connection_pre_fp32"),
    ("nn__hyper__post", "nn__vector__attention_hyper_connection_post"),
    ("nn__hyper__post_fp32", "nn__vector__attention_hyper_connection_post_fp32"),
    ("nn__hyper__collapse_fp32", "nn__vector__attention_hyper_connection_collapse_fp32"))})
RETIRED_WORDS.update({"nn__expert__misses": "(nn__element_cache__counter 'misses), a count by its name, from v2.0.0",
                      "nn__turboquant__decode": "(nn__matrix__convert matrix out), over matrices, from v2.0.0",
                      "nn__turboquant__encode": "(nn__matrix__convert matrix out), over matrices, from v2.0.0"})
# ⭐ THE CONVERSIONS AND PRODUCTS THE GENERIC VERBS AND THEIR TYPED OPERATORS ANSWER (⚖ 2026-12-06 "MARKED FOR RETIREMENT").
RETIRED_WORDS.update({"nn__matrix__decode": "(nn__matrix__convert matrix out), from v2.0.0",
                      "nn__matrix__encode": "(nn__matrix__convert matrix out), from v2.0.0",
                      "nn__vector__decode": "(nn__vector__convert vector out), from v2.0.0",
                      "nn__vector__encode": "(nn__vector__convert vector out), from v2.0.0",
                      "nn__matrix__matvec_transposed": "(nn__vector__matrix_transpose_multiply_vector weights in out), over a matrix "
                                                       "and vectors, from v2.0.0",
                      "nn__turboquant__gemv_int8": "(nn__vector__matrix_multiply_vector_int8_tq<N>_tqfp16_fp16 weights in out), "
                                                   "over a matrix and vectors, from v2.0.0"})
# ⭐ AND THE VECTOR'S, NAMED WITH THEIR COUNT TAKEN FROM THEIR VECTORS (NN-244, the night of 12-06).
RETIRED_WORDS.update({old: "%s, its name from v2.0.0, its count its vectors'" % new for old, new in (
    ("nn__vector__pointwise_mul", "nn__vector__pointwise_multiply"), ("nn__vector__scale_at", "nn__vector__scale_by_element"),
    ("nn__vector__l2norm", "nn__vector__l2_normalize"), ("nn__vector__at", "nn__result__element_at"),
    ("nn__vector__get_values_at", "nn__vector__elements_at"), ("nn__vector__range", "nn__vector__view"),
    ("nn__matrix__convert_tq1_to_tqfp16", "nn__matrix__convert_tq1_tqfp16"),
    ("nn__matrix__convert_tq2_to_tqfp16", "nn__matrix__convert_tq2_tqfp16"),
    ("nn__matrix__convert_tq3_to_tqfp16", "nn__matrix__convert_tq3_tqfp16"),
    ("nn__matrix__convert_tq4_to_tqfp16", "nn__matrix__convert_tq4_tqfp16"),
    ("nn__matrix__convert_tq5_to_tqfp16", "nn__matrix__convert_tq5_tqfp16"),
    ("nn__matrix__convert_tq8_to_tqfp16", "nn__matrix__convert_tq8_tqfp16"),
    ("nn__matrix__convert_tqfp16_to_tq4", "nn__matrix__convert_tqfp16_tq4"),
    ("nn__matrix__convert_tqfp16_to_tq8", "nn__matrix__convert_tqfp16_tq8"),
    ("nn__matrix__convert_fp16_to_tqfp16", "nn__matrix__convert_fp16_tqfp16"),
    ("nn__matrix__convert_tqfp16_to_fp16", "nn__matrix__convert_tqfp16_fp16"),
    ("nn__vector__convert_tq1_to_tqfp16", "nn__vector__convert_tq1_tqfp16"),
    ("nn__vector__convert_tq2_to_tqfp16", "nn__vector__convert_tq2_tqfp16"),
    ("nn__vector__convert_tq3_to_tqfp16", "nn__vector__convert_tq3_tqfp16"),
    ("nn__vector__convert_tq4_to_tqfp16", "nn__vector__convert_tq4_tqfp16"),
    ("nn__vector__convert_tq5_to_tqfp16", "nn__vector__convert_tq5_tqfp16"),
    ("nn__vector__convert_tq8_to_tqfp16", "nn__vector__convert_tq8_tqfp16"),
    ("nn__vector__convert_tqfp16_to_tq4", "nn__vector__convert_tqfp16_tq4"),
    ("nn__vector__convert_tqfp16_to_tq8", "nn__vector__convert_tqfp16_tq8"),
    ("nn__vector__convert_fp16_to_tqfp16", "nn__vector__convert_fp16_tqfp16"),
    ("nn__vector__convert_tqfp16_to_fp16", "nn__vector__convert_tqfp16_fp16"),
    ("nn__vector__convert_fp16_to_fp32", "nn__vector__convert_fp16_fp32"),
    ("nn__matrix__multiply_vector_tq1_tqfp16_int8", "nn__vector__matrix_multiply_vector_int8_tq1_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_tq2_tqfp16_int8", "nn__vector__matrix_multiply_vector_int8_tq2_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_tq3_tqfp16_int8", "nn__vector__matrix_multiply_vector_int8_tq3_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_tq4_tqfp16_int8", "nn__vector__matrix_multiply_vector_int8_tq4_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_tq5_tqfp16_int8", "nn__vector__matrix_multiply_vector_int8_tq5_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_tq8_tqfp16_int8", "nn__vector__matrix_multiply_vector_int8_tq8_tqfp16_fp16"),
    ("nn__matrix__row", "nn__vector__matrix_row"),
    ("nn__matrix__row_to_vector", "nn__vector__copy_matrix_row"),
    ("nn__vector__list_as_matrix", "nn__matrix__from_vectors"),
    ("nn__buffer__read", "nn__result__read"),
    ("nn__matrix__top_k_rows", "nn__matrix__top_k"),
    ("nn__vector__argmax", "nn__result__argmax"),
    ("nn__vector__argmax_fp16", "nn__result__argmax_fp16"),
    ("nn__vector__dot_product", "nn__result__dot_product"),
    ("nn__vector__dot_product_fp16_fp16", "nn__result__dot_product_fp16_fp16"),
    ("nn__vector__element_at", "nn__result__element_at"),
    ("nn__vector__draw", "nn__result__draw"),
    ("nn__vector__exp_fp16", "nn__vector__exp_fp16_fp16"),
    ("nn__vector__softplus_fp16", "nn__vector__softplus_fp16_fp16"),
    ("nn__vector__tanh_fp16", "nn__vector__tanh_fp16_fp16"),
    ("nn__vector__softmax_fp16", "nn__vector__softmax_fp16_fp16"),
    ("nn__vector__sigmoid_fp16", "nn__vector__sigmoid_fp16_fp16"),
    ("nn__vector__l2_normalize_fp16", "nn__vector__l2_normalize_fp16_fp16"),
    ("nn__vector__scale_fp16", "nn__vector__scale_fp16_fp16"),
    ("nn__vector__add_fp16_fp16", "nn__vector__add_fp16_fp16_fp16"),
    ("nn__vector__add_fp32_fp32", "nn__vector__add_fp32_fp32_fp32"),
    ("nn__vector__pointwise_multiply_fp16_fp16", "nn__vector__pointwise_multiply_fp16_fp16_fp16"),
    ("nn__vector__scale_by_element_fp16", "nn__vector__scale_by_element_fp16_fp16_fp16"),
    ("nn__vector__rmsnorm_fp16", "nn__vector__rmsnorm_fp16_fp16_fp16"),
    ("nn__vector__rmsnorm_fp32", "nn__vector__rmsnorm_fp32_fp16_fp16"),
    ("nn__matrix__multiply_vector", "nn__vector__matrix_multiply_vector"),
    ("nn__matrix__multiply_vector_tq1_tqfp16", "nn__vector__matrix_multiply_vector_tq1_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_int8_tq1_tqfp16", "nn__vector__matrix_multiply_vector_int8_tq1_tqfp16_fp16"),
    ("nn__matrix__multiply_matrix_tq1_tqfp16", "nn__matrix__matrix_multiply_tq1_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_tq2_tqfp16", "nn__vector__matrix_multiply_vector_tq2_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_int8_tq2_tqfp16", "nn__vector__matrix_multiply_vector_int8_tq2_tqfp16_fp16"),
    ("nn__matrix__multiply_matrix_tq2_tqfp16", "nn__matrix__matrix_multiply_tq2_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_tq3_tqfp16", "nn__vector__matrix_multiply_vector_tq3_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_int8_tq3_tqfp16", "nn__vector__matrix_multiply_vector_int8_tq3_tqfp16_fp16"),
    ("nn__matrix__multiply_matrix_tq3_tqfp16", "nn__matrix__matrix_multiply_tq3_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_tq4_tqfp16", "nn__vector__matrix_multiply_vector_tq4_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_int8_tq4_tqfp16", "nn__vector__matrix_multiply_vector_int8_tq4_tqfp16_fp16"),
    ("nn__matrix__multiply_matrix_tq4_tqfp16", "nn__matrix__matrix_multiply_tq4_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_tq5_tqfp16", "nn__vector__matrix_multiply_vector_tq5_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_int8_tq5_tqfp16", "nn__vector__matrix_multiply_vector_int8_tq5_tqfp16_fp16"),
    ("nn__matrix__multiply_matrix_tq5_tqfp16", "nn__matrix__matrix_multiply_tq5_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_tq8_tqfp16", "nn__vector__matrix_multiply_vector_tq8_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_int8_tq8_tqfp16", "nn__vector__matrix_multiply_vector_int8_tq8_tqfp16_fp16"),
    ("nn__matrix__multiply_matrix_tq8_tqfp16", "nn__matrix__matrix_multiply_tq8_tqfp16_fp16"),
    ("nn__matrix__multiply_vector_fp16_fp16", "nn__vector__matrix_multiply_vector_fp16_fp16_fp16"),
    ("nn__matrix__multiply_matrix", "nn__matrix__matrix_multiply"),
    ("nn__matrix__multiply_matrix_fp16_fp16", "nn__matrix__matrix_multiply_fp16_fp16_fp16"),
    ("nn__matrix__transpose_multiply_vector", "nn__vector__matrix_transpose_multiply_vector"),
    ("nn__matrix__transpose_multiply_vector_fp16_fp16", "nn__vector__matrix_transpose_multiply_vector_fp16_fp16_fp16"),
    ("nn__matrix__transpose_multiply_vector_fp32_fp16", "nn__vector__matrix_transpose_multiply_vector_fp32_fp16_fp16"),
    ("nn__matrix__delta_update_readout_rmsnorm_gate", "nn__vector__delta_update_readout_rmsnorm_gate"),
    ("nn__attention__decode", "nn__vector__attention_decode"),
    ("nn__attention__residual", "nn__vector__attention_residual"),
    ("nn__attention__residual_tq", "nn__vector__attention_residual_tq"),
    ("nn__attention__merge", "nn__vector__attention_merge"),
    ("nn__attention__finish", "nn__vector__attention_finish"),
    ("nn__attention__absorb", "nn__vector__attention_absorb"),
    ("nn__attention__expand", "nn__vector__attention_expand"),
    ("nn__attention__softmax_sink", "nn__vector__attention_softmax_sink"),
    ("nn__attention__score", "nn__vector__attention_score"),
    ("nn__attention__mix", "nn__vector__attention_mix"),
    ("nn__attention__states", "nn__vector__attention_states"),
    ("nn__attention__hyper_connection_pre", "nn__vector__attention_hyper_connection_pre"),
    ("nn__attention__hyper_connection_pre_fp32", "nn__vector__attention_hyper_connection_pre_fp32"),
    ("nn__attention__hyper_connection_post", "nn__vector__attention_hyper_connection_post"),
    ("nn__attention__hyper_connection_post_fp32", "nn__vector__attention_hyper_connection_post_fp32"),
    ("nn__attention__hyper_connection_collapse_fp32", "nn__vector__attention_hyper_connection_collapse_fp32"),
    ("nn__attention__kimi_delta_step", "nn__vector__attention_kimi_delta_step"),
    ("nn__attention__rows", "nn__matrix__attention_layer"),
    ("nn__mlp__apply", "nn__vector__mlp"),
    ("nn__mlp__rows", "nn__matrix__mlp"),
    ("nn__rope__angles", "nn__vector__rope_angles"),
    ("nn__engram__gate_fp32", "nn__vector__engram_gate_fp32"),
    ("nn__engram__rows", "nn__matrix__engram_lookup"),
    ("nn__partials__reduce", "nn__vector__partials_reduce"),
    ("nn__deltanet__readout", "nn__vector__deltanet_readout"),
    ("nn__deltanet__step", "nn__vector__deltanet_step"),
    ("nn__rope__apply", "nn__vector__rope_apply"),
    ("nn__rope__interleaved", "nn__vector__rope_interleaved"),
    ("nn__vector__widen", "nn__vector__convert_fp16_fp32"), ("nn__vector__add_fp32", "nn__vector__add_fp32_fp32_fp32"),
    ("nn__vector__l2clip", "nn__matrix__l2_clip"), ("nn__vector__top_k_rows", "nn__matrix__top_k"),
    ("nn__softmax__apply", "nn__vector__softmax"), ("nn__sigmoid__apply", "nn__vector__sigmoid"))})
_RETIRED = re.compile(r"(?<![\w-])(%s)(?![\w-])" % "|".join(RETIRED_WORDS))


def retired_words(text):
    """The retired words a program's text names and does not define, in the order it first names them — its `;`
    comments left out, so a comment that mentions one refuses nothing."""
    text = re.sub(r";[^\n]*", "", text)
    named = []
    for m in _RETIRED.finditer(text):
        word = m.group(1)
        if word not in named and not re.search(r"\(defun\s*\(\s*%s[\s)]" % re.escape(word), text):
            named.append(word)
    return named


# ⭐ THE OPTIONS RETIRED, each with what does its work now (⚖ 2026-11-26 *"yes agreed that card exclusive and experts from
#   mapped should be removed. the tuning knobs are not user options, so the autotune can deal with them and if they dont
#   help anymore they can go"*): a config written for an earlier release that names one is refused at the boot with
#   what to change, where the runtime would otherwise stop on an option it does not take. One a runtime still takes
#   (GLM's `card_line`, the prompt's promotion line) is that runtime's option still.
RETIRED_OPTIONS = {
    "card_exclusive": "where the experts are decides the card's tier now — in RAM it copies from them, read from the disk "
                      "it keeps nothing in RAM the card holds: remove card_exclusive",
    "card_duplex": "the exclusive tier's measure, retired with it: remove card_duplex",
    "card_duplex_line": "the exclusive tier's measure, retired with it: remove card_duplex_line",
    "card_free": "the exclusive tier's landing slots, retired with it: remove card_free",
    "card_line": "this model's was the exclusive tier's prompt line, retired with it: remove card_line",
    "experts_in_ram": "the layers experts_from 'mapped' copied into RAM, retired with it: remove experts_in_ram",
}
# ...and the values retired of an option a runtime still takes
RETIRED_VALUES = {
    ("experts_from", "mapped"): "the file mapped over the experts' slots, the system's page cache their cache — 'disk' "
                                "reads them from it into a cache of their own: set experts_from 'disk', or leave it out "
                                "for the boot to choose",
}


def retired_value(option, value):
    """The refusal's text for `option` set to `value` where that value is retired, else None."""
    why = RETIRED_VALUES.get((option, value)) if isinstance(value, str) else None
    return None if why is None else "retired in 1.8.0 — %s %r: %s" % (option, value, why)


def retired_options(options, takes):
    """Refused, naming what to change, where `options` names one a runtime that takes `takes` has retired, or sets one
    to a value retired."""
    options = options or {}
    said = ["%s: %s" % (k, RETIRED_OPTIONS[k]) for k in RETIRED_OPTIONS if k in options and k not in takes]
    said += ["%s %r: %s" % (k, v, RETIRED_VALUES[(k, v)]) for (k, v) in RETIRED_VALUES if options.get(k) == v]
    if said:
        raise Refused("retired in 1.8.0 — %s" % "; ".join(said))


# ⭐ A PACK CARRIES A PROGRAM FOR EACH RELEASE WHOSE PROGRAM CHANGED, `lisp/v<X.Y.Z>/`, and a boot reads the one of the
#   highest release at or below its own: an older release keeps reading the program written for its words, so a pack
#   an older engine reads never needs a `defun` of a word a newer one retired. ⚖ 2026-11-06 *"lisp would have
#   subfolders and you only pick ones with your version number or lower … this way we dont need to backport older verbs
#   as defun either"*. `lisp/dev/` — a development box's, the tree's files (▶ scripts/model_lisp.py) — comes before
#   them all; a `lisp/` with neither holds its files itself, a pack's layout before v0.24.0.
DEV = "dev"


def choose(names, release=None):
    """Of a `lisp/`'s subfolder names, the `v<X.Y.Z>` of the highest release at or below `release` (this one's,
    `version.RELEASE`); None when none is."""
    top = parse(release or RELEASE)
    found = [(parse(n), n) for n in names if n.startswith("v") and parse(n) is not None and parse(n) <= top]
    return max(found)[1] if found else None


def newer(names, release=None):
    """Of a `lisp/`'s subfolder names, those of a release above `release` (this one's), oldest first: programs for a
    later engine than this."""
    top = parse(release or RELEASE)
    return [n for _, n in sorted((parse(n), n) for n in names
                                 if n.startswith("v") and parse(n) is not None and parse(n) > top)]


def program_dir(lisp, release=None):
    """The folder within a `lisp/` whose files this engine reads as the program: `dev/` when there is one, else the
    `v<X.Y.Z>/` of the highest release at or below this one's, else `lisp/` itself."""
    if os.path.isdir(os.path.join(lisp, DEV)):
        return os.path.join(lisp, DEV)
    names = [n for n in os.listdir(lisp) if os.path.isdir(os.path.join(lisp, n))] if os.path.isdir(lisp) else []
    chosen = choose(names, release)
    return os.path.join(lisp, chosen) if chosen else lisp


def architecture_of(path):
    """A model folder's architecture, read from its config.json alone — what `ModelFolder.architecture` answers, for a
    caller deciding a boot's options before the bundle is opened."""
    cfg = os.path.join(os.path.abspath(path), "config.json")
    if not os.path.isfile(cfg):
        raise Refused("%s has no config.json" % os.path.abspath(path))
    whole = json.load(open(cfg))
    return whole.get("text_config", whole).get("model_type", "")


class ModelFolder:
    def __init__(self, path, lora=None):
        self.path = os.path.abspath(path)
        cfg = os.path.join(self.path, "config.json")
        if not os.path.isfile(cfg):
            raise Refused("%s has no config.json — carry the model's files into it with "
                          "`nn_pack_model.py --raw RAW --out %s --carry-only`" % (self.path, self.path))
        whole = json.load(open(cfg))
        self.config = whole.get("text_config", whole)
        # the end of a turn where no generation config names it (DeepSeek-V4.1's repository carries none), as Hugging Face's
        # generate falls back to the model's config
        self.eos = whole.get("eos_token_id", self.config.get("eos_token_id", []))
        self.generation = {}
        gen = os.path.join(self.path, "generation_config.json")
        if os.path.isfile(gen):
            self.generation = json.load(open(gen))
        self.bundle = NL.Bundle(self.path, lora=lora)
        self.manifest = self.bundle.manifest
        self.lora = lora

    @property
    def architecture(self):
        return self.config.get("model_type", "")

    @property
    def lisp(self):
        """The folder this engine reads the model's program from (▶ `program_dir`): `lisp/dev/`, `lisp/v<X.Y.Z>/` or
        `lisp/`."""
        return program_dir(os.path.join(self.path, "lisp"))

    def has_program(self, name):
        """Whether the program this engine reads has the file `<name>.lisp` — a part a release before it did not have."""
        return os.path.isfile(os.path.join(self.lisp, name + ".lisp"))

    def program(self, name):
        """`<name>.lisp` of the program this engine reads in this folder (▶ `lisp`) — a file of the model's program,
        which travels with the model: the boot reads it and the evaluator runs it. Refused when the folder has none."""
        path = os.path.join(self.lisp, name + ".lisp")
        shown = os.path.relpath(path, self.path)
        model = os.path.basename(self.path.rstrip(os.sep))
        if not os.path.isfile(path):
            raise Refused("%s has no %s — a file of the model's program. `silvann download %s` fetches what the folder "
                          "lacks of its pack, this release's program with it; a pack that does not carry the file is its "
                          "uploader's to fix. A folder of your own takes its family's files from the release's lisp/"
                          % (self.path, shown, model))
        with open(path, encoding="utf-8", errors="replace") as f:
            named = retired_words(f.read())
        if named:
            raise Refused("%s's %s names %s, which this engine does not have: the program was written for an older "
                          "release. `silvann download %s` fetches this release's program from the pack; a program of "
                          "your own uses %s" % (self.path, shown, ", ".join(named), model,
                                                "; ".join("%s for %s" % (RETIRED_WORDS[w], w) for w in named)))
        return path

    def loras(self):
        d = os.path.join(self.path, "loras")
        return sorted(n for n in os.listdir(d)
                      if any(os.path.isfile(os.path.join(d, n, f)) for f in ("pack.json", "mask.json"))) if os.path.isdir(d) else []

    def lora_about(self, name):
        """A LoRA of this folder: its `kind` — "adapter", whose matrices are written into the model's own between
        conversations, or "rank1-mask", applied beside them and so chosen when the model boots — and the `description`
        its maker wrote of what it is for, from its `pack.json` or `mask.json` ("" when it has none)."""
        d = os.path.join(self.path, "loras", name)
        if os.path.isfile(os.path.join(d, "mask.json")):
            return dict(kind="rank1-mask", description=json.load(open(os.path.join(d, "mask.json"))).get("description", ""))
        return dict(kind="adapter", description=json.load(open(os.path.join(d, "pack.json"))).get("description", ""))

    def identity(self):
        """What a conversation records and checks: the model — the raw weights it was packed from and how — and
        the LoRA it runs with, or none."""
        m = self.manifest
        how = json.dumps(dict(rotation=m["rotation"], codec=m["codec"], policy=m["policy"], residual=m.get("residual")),
                         sort_keys=True)
        ident = dict(model=m["source"]["index_sha"], packing=hashlib.sha256(how.encode()).hexdigest()[:16],
                     architecture=self.architecture, lora=None)
        if self.bundle.lora is not None:
            ident["lora"] = dict(name=self.bundle.lora["name"], weights=self.bundle.lora["adapter"]["weights_sha"])
        return ident

    def end_tokens(self):
        eos = self.generation.get("eos_token_id", self.eos)
        return set(eos if isinstance(eos, list) else [eos])
