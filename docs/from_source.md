# SiLVANN from source — the installer on Windows, the build on Linux

The container on Linux and the portable app on Windows and Linux need no compiler and no install
([`../README.md`](../README.md#quick-start)). These two build SiLVANN for the machine it runs on and leave a `silvann` command
that updates it in place.

## Windows: the installer

You need Python 3.11 to 3.14, Git and your card's driver; if Python or Git is missing, `winget install -e --id
Python.Python.3.12` and `winget install -e --id Git.Git`, then open a new PowerShell. In PowerShell — your own, not an
administrator's, which starts in Windows' own folder — in the folder SiLVANN should go under:

```powershell
curl.exe -fsSLO https://raw.githubusercontent.com/eval-apply-labs/SiLVANN/HEAD/install.ps1
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

The installer ends by asking for this machine's account: a name and a password of your own, SiLVANN's sign-in. Then,
in a new PowerShell (the `silvann` command is on the path from there), `silvann ui`: the chat opens at
http://localhost:8090 and you sign in; in **Options**, **Download models** fetches a model and **start** runs it. To update,
`silvann update`; the models and the conversations stay.

The libraries GitHub built for the release are signed by Eval Apply Consulting LTD from v1.0.0, and Windows 11's Smart
App Control lets them load. Libraries built on the PC are not signed: where Smart App Control is on, some PCs let them
load and others do not. `.\install.ps1 -FromSource` builds them on the PC, with Visual Studio's Build Tools and their
Clang tools, and CUDA's toolkit for an NVIDIA card ([`users.md`](users.md#on-windows), which has the line that
installs them).
On Windows the model's shell starts switched off ([`tools.md`](tools.md#where-the-models-commands-reach)).

## Linux, from source

One line builds SiLVANN in `./silvann` for this machine's CPU and card, installs nothing system-wide, asks for no
system password, and leaves a `silvann` command. It ends by asking for this machine's account — a name and a password
of your own, SiLVANN's sign-in ([`users.md`](users.md#several-people-on-one-server-a-user-each)); `silvann ui`
then opens the chat at http://localhost:8090, where you sign in and **Options** downloads a model and starts it:

```bash
curl -fsSL https://raw.githubusercontent.com/eval-apply-labs/SiLVANN/HEAD/install.sh | bash
silvann ui
```

`silvann help` lists the rest; `silvann update` updates, and the models and the conversations stay. The compilers a
card needs, building by hand, and keeping the models on another drive: [`users.md`](users.md).
