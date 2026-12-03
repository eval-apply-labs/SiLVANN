# The UI

The chat in a browser: `silvann ui`, or `venv/bin/python silvann_ui.py --port 8090` from the release's folder, then
http://localhost:8090. It only talks HTTP to a SiLVANN server, on this machine or
another one; it can also start and stop a server on this machine (**Options**).

## The left drawer

From the top:

- **Dark mode** / **Light mode**: the page's colours. The choice is kept for this browser.
- **Help**: this guide and the release's documents.
- **Options** (an admin's alone): the models on this machine, their configs, a server to start and stop, and whether
  the machine is single user or multi user ([below](#single-user-or-multi-user)).
- **Users** (an admin's alone): who signs in, and how, and the space each account may take.
- **Account**: your own name on this machine, your password, **sign out**, and **your space**: what your account
  keeps and what occupies it — each conversation's transcript, state and files, and your shared folder — with what you
  delete, archive, download and upload there ([users.md](users.md#several-people-on-one-server-a-user-each)). A
  conversation's **files** are what you sent to it and what its model made beside it, each downloaded there, the
  model's marked *made by the model*.
- **Chat**: the conversations, under the Chat row. Click one to open it.

The dot next to "SiLVANN" is the server's state: **gray** not asked yet, **green** answering, **red** unreachable. Its
tooltip names the model. Which server the UI talks to is chosen at the bottom of **Options** ([below](#options-a-server-on-this-machine)).

## Conversations

Each conversation in the list has an icon:

- a **chip**: the server holds it now, so it answers at once;
- a **bubble**: it is saved on the server's disk, and is read back when it is opened and written to;
- a **lock**: it has a password;
- a **box**: it is archived — its transcript kept, its state given up: it is shown, and no more is sent to it;
- a **⚠** after its name: it belongs to another model than the one the server runs, and that server will not open it.

The arrow at its right opens its menu: **Rename**; **Export full session**, a `.silvann.tar` with its state and the
files sent to it and made in it, which another server running the same model can import; **Export chat history
(.md)**, its messages as a Markdown file; **Archive**, which gives up its state — most of the space it takes — and
keeps its transcript and files, for good: it is not opened again; **Delete**, which removes it from the server's disk, the files sent to it with it.

**+ new** starts one. The dialog shows the model's context window (its config's `max_context`), how much RAM it takes
saved, and on a model over several cards each card's share of its cache. **import** takes a `.silvann.tar` exported
earlier, and is refused when it was made with another model.

A conversation opened from the list waits off the card. A banner says so; typing a message, or **Activate**, brings it
on.

When the server starts serving another model — started from Options, or by anyone else — the chat closes the
conversation the last model made, says which model serves now, and the list shows that model's conversations; a model
with none gets one, open and empty. An answer running holds the chat as it is: a subagent the card is lent to shows its
own model on the server until the answer is done.

## The chat

The top bar, left to right:

- **The conversation's name.**
- **The speed**: tokens a second while an answer streams, then the answer's tokens and time. A picture model says how far
  its picture has got here.
- **The context meter**: the conversation's tokens of the most the model takes, as "4,210 / 32,768". The bar turns
  amber at three quarters and red at nine tenths. Its total is the context the server booted with. With
  `"max_context": "auto"` that is the model's whole length where the card holds it.
- **thinking mode**: the model thinks before it answers, where the model can. It applies from the next message.
- **show thinking**: each answer's thinking is shown, in a section headed "thinking". Off, it is hidden, and
  "thinking…" shows while the model thinks.
- **tools**: the model's tool, a Lisp REPL on the server's machine ([`tools.md`](tools.md)). A conversation that began
  without it cannot turn it on. Beside it, what the tool may do without asking you:
  - **ask first** reads in its workspace, and asks for anything else;
  - **reads unasked** reads anywhere, and asks to write, run a command or fetch a page;
  - **full auto** asks nothing.
- **The lock**: set, change or remove the conversation's password. Others using the same server then cannot open it.

A run of the model's calls to its tool is folded in a section headed "tool · N calls": each call after `>`, its value
under it. A long line there, or in the thinking, wraps; in an answer, code keeps its lines and scrolls sideways. Every
block of code has a **copy** button in its top corner.
When a call needs your answer, a card below the messages says what the model asks to do, with **allow once** and
**refuse**; for a read also **allow the folder**, after which every conversation reads there without asking. The chat
scrolls to the card when it appears.

While an answer is being written the chat follows it as long as you are at the bottom; scrolled up — to read the
thinking, say — the view stays where you put it, and scrolling back to the bottom follows the answer again. Leaving the
page does not stop the answer: back on the page, or in a new tab of the same browser, it is still being written there,
and the conversation is yours to go on with.

Below the messages:

- **📎** attaches a file to the next message. A document (PDF, Word, text, Markdown, CSV, JSON) is read as text by any
  model. A picture or a video needs a model that reads them: the Qwen models and GLM 5.3 Flash. The server reads it when
  it is attached, a chip shows it, and the message carries it. It stays in the conversation and is saved with it.
  Any file can be sent: it is kept with the conversation — private to it, deleted with it — and named to the model.
  A document's chip says how the message will carry it: **in the message**, a small one's text; or **kept as a file
  for the model to look into**, a larger one's — not read whole, the model searches it and reads the lines it needs.
  Click that chip to put all of it in the message instead, as much as the conversation has room for; click again to
  keep it as a file ([`tools.md`](tools.md#a-document-you-attach)).
- **A file the model made** for you in a turn — downloaded or generated by its tool into the conversation's attached
  folder, beside what you sent, as the conversation's system prompt tells it to — is a green chip under that turn's
  answer: click it to download the file. Where the file has been deleted since, the click says so. **Account** lists
  the same files under the conversation, marked *made by the model*
  ([`tools.md`](tools.md#a-file-the-model-makes)).
- **The message box**: **Enter** sends, **Shift+Enter** is a new line.
- **The send button** becomes a stop button while an answer streams, and stops it. An answer runs until the model is
  done, you stop it, or the conversation reaches its context.

One conversation is answered at a time. A message sent while another is being answered waits ("⏳ waiting my turn…")
and then streams.

**A picture model** (Qwen-Image 2.1) makes a picture of each message, shown in the chat and saved with the conversation.
Its chat has no thinking and no tool switches, and no context meter.

## Single user or multi user

The UI asks for a sign-in before anything else. On a machine with no account yet, its first page asks for one instead
— a name and a password of your own: the machine's admin, who keeps the conversations the machine already held.

Single user, one account at a time signs in and has the machine until it signs out, ten minutes pass with nothing
asked of it, or SiLVANN is opened again; another account's sign-in is refused meanwhile, saying who has it. A sign-in
is over ten minutes after you last touched the page or the model last finished answering, whichever is later, and a
wrong password costs a minute (▶ [users.md](users.md)). An admin's model reaches the machine as the tools file lets
it, and the UI is reached from this machine alone. Multi user, the accounts are signed in side by side, each one's model
works in its own folder, and the UI listens on the network. In both, each account sees only its own conversations, and
only an admin sees **Options** and **Users**: for anyone else those panels are never built. **Options → Single user or
multi user** switches, after asking: SiLVANN stops the model and starts again. Multi user, the same place says where
other machines reach the UI. In **Users** an admin adds and removes users, makes them admins or not, and sets a password
for one who does not sign in with an organisation's account; in **Account** each user changes their own password and
signs out. The whole story: [`users.md`](users.md#several-people-on-one-server-a-user-each).

## Options: a server on this machine

**Send conversations to**, at the bottom, is the server the UI talks to:
- **this machine**: the one started here, at its **Port** (`http://localhost:8765` by default);
- **remote**: a server started on another machine — its **Address** appears, and **connect** asks it. That server is
  started and stopped on its own machine.

**Version**, at the bottom, says the version this copy of SiLVANN runs. Whether a newer release is out is asked of
GitHub only when you press **check for a newer release** — never by itself, not when Options opens and not when
SiLVANN starts — and nothing is sent but the question, and nothing is downloaded. Where a newer one is out it says so
with the way to it for this kind of install: the portable app's own updater, `update\windows.exe` (on Linux
`update/linux.sh`), opened with SiLVANN closed ([`users.md`](users.md#updating-the-portable-app)); the container's
line, run on its host; `silvann update` for an install.

**The server's tools**, below it, lists what the model's REPL reaches on the server's machine, as its tools file sets
it up ([`tools.md`](tools.md#the-tools-file)): each tool on, switched off, or not available and why, with its
settings — a key shown only as `(set)`. The file is edited on the server's machine. **Rebuild the tools** reads the
file and the skills again, gives each skill installed since its entry in the file, and checks again what each tool
needs — after you install a skill, start a SearXNG or change a setting. Every open conversation has the result at its
next call: a tool switched off answers so, and the model's `(help)` says it.

**Download models** lists the models this release can fetch, their sizes and which are here. A pack's name opens its
page on Hugging Face, and **made from** the original model's: its makers' card, and the license the pack carries.
- **download** fetches one from Hugging Face into the data folder's `models/`, with its progress. One downloads at a
  time. A download is refused when the disk has less room than the model needs; stopped and started again, it keeps the
  files it finished.
- A model that is here says **update** when its pack on Hugging Face has a newer version (its `version.json`) than
  the folder's, or **done**; **update** fetches the files that changed alone, with its progress. The versions are
  read when the panel opens and after each download; a pack holding a program for a later release than this one says a
  newer SiLVANN is out (`silvann update`). A model shown only as **here** could not be checked — its pack has no version
  yet, or Hugging Face did not answer (the reason on the word).
- A **Hugging Face token** (read access, from huggingface.co/settings/tokens) makes the downloads faster. **save**
  checks it with Hugging Face and keeps it for every download after; **forget** removes it.
- **use Xet**, beside it, ticked: the downloads go over Hugging Face's Xet transfer, its client's default. Where they
  crawl — an antivirus scanning Xet's cache on disk, a slow disk — untick it, and the next download goes over plain
  HTTP. The setting is the file `.huggingface_no_xet` in the data folder (there: plain HTTP); `HF_HUB_DISABLE_XET=1` in
  the environment does the same for `silvann` at a terminal.

Pick a **model** and one of its **configs**, a **Port**, and **start**. The UI runs the server, connects to
it, and shows its output in the **Subprocess log**. Under **status** the server says what it chose for this machine:
where the experts are, the tier on the card, the context. A server that cannot start says why there, and what to change.
**stop** saves the conversations and stops it.

**Download models** (collapsed once a model is here) fetches them. **Config** (collapsed) names the config to run: every setting
a config leaves out is chosen for the machine at each boot, so the downloaded `default.json` is the one to run, and a
config of your own is for holding a setting where you want it.

A config is a file in the model's `configs/`. **new config** writes one with every key the server reads at its default,
**edit selected** opens one as JSON, **autotune** forgets the setup chosen for this machine so the next start tests the
setups again (the configs are not changed), and **delete selected** removes one (not the model). **config guide** — beside them,
and in the editor — opens [`config.md`](config.md), which says what every key and every model's option does. For example:

```json
{ "max_context": "auto", "thinking": true, "tools": "chill", "lora": null, "sampler": "generation", "options": { } }
```

## Where things are

- **The data folder** holds the models and the conversations: `models/<name>/` and
  `users/<name>/user_sessions/<model>/<id>/`, each account's own, on
  the server's machine. It is the release's folder, or the one `silvann data <folder>` named (for `silvann ui` and
  `silvann serve`), or `SILVANN_DATA`. In a container built from `docker/` it is `/data`, the folder of yours the
  container is given (`~/SiLVANN` in [`docker/README.md`](../docker/README.md)).
- **The tools file**: `tools/default.json` in the data folder — which of the REPL's tools are on, and their settings,
  keys too ([`tools.md`](tools.md#the-tools-file)).
- **A model's folder**: its configs, and the programs it runs as written at its last start
  (`models/<name>/programs.lisp`). The setup the server chose is kept there too (`autotune.json`).
- **The UI's own settings** (the endpoint, the last conversation, the conversations' passwords you typed): kept by the
  UI, on its machine, for this browser — in `.nicegui/` beside `silvann_ui.py`, or `/data/.nicegui` in a container
  built from `docker/`. The passwords are there as you typed them.
- **The Hugging Face token** that Options saves: `.huggingface_token` in the data folder, readable by its owner alone.
  A copy of the data folder carries it, and the UI's settings with the passwords:
  **forget** the token, and remove `.nicegui/`, before giving such a copy to someone else.
