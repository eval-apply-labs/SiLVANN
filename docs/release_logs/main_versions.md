# SiLVANN's major versions

Within a major an update keeps the models and the conversations working. What changes in a way that can break them comes
with the next major. Each major below says what it changed, with a link to its own release log, where every release of
that major is listed, newest first.

## 4.x: a model stands itself up by its own program

[`v4.md`](v4.md): the newest is v4.0.2.

- A model's Lisp program reads its `config.json`, reserves the card's memory and reads its weights, which the Python
  loader did before. A 4.x engine reads only a 4.x program. A model downloaded under 3.x keeps its weights and fetches its
  4.x program at its first boot. A folder with no 4.x program that cannot reach its pack (offline) is refused, with how to
  fetch it.
- A program opens files only inside its model's folder. A model folder whose parts (`layers/`, `global.pkl`) are symbolic
  links to somewhere else is refused. Link the folder, not its parts.
- The Python boot is deprecated. Every 4.x release still has it, for the setups and models that have no load program
  yet; 5.0.0 removes it.

## 3.x: some of the language's words and forms renamed

[`v3.md`](v3.md)

- What 2.x called a picture is a `closure_form`, `(view names)` is `(closure_starter_bindings names)`, and the bindings'
  words are `sys__closure_bindings__*`. A program that names one of 2.x's words or forms is refused at its boot, with the
  new name. Every model's program comes with the update, and the conversations keep working.
- A call reads its parts in the order they are written.

## 2.x: the engine's words renamed

[`v2.md`](v2.md)

- Every verb is named for its package, its object and what it does (`sys__answer__wait` where 1.x said
  `sys__wait_for_result`), and nn's verbs take typed vectors. A program naming a word 2.0.0 renamed is refused with the
  word's new name.
- The packs carry 2.0.0's programs beside 1.x's, so a 1.x installation keeps reading its own. A Ministral conversation
  saved by 1.x reads its tokens again the first time it continues, because its cache changed form.

## 1.x: performance

[`v1.md`](v1.md)

- 1.0.0 is 0.29.1's engine, with the models and the conversations of every 0.x release carried over as they are. The
  containers have a major of their own: `:1-amd` and `:1-nvidia`, while `:0-amd` and `:0-nvidia` stay 0.29.1. The Windows
  libraries are signed from 1.0.0 on.

## 0.x: the first releases

[`v0.md`](v0.md): every release up to 0.29.1.
