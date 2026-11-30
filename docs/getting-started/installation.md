# Installation

Sequre installs with one command on Linux (x86_64, aarch64) and macOS 15 or later (Apple Silicon):

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/0xTCG/sequre/develop/scripts/install.sh)"
```

The installer puts Sequre, and the Codon compiler it runs on, into `~/.sequre` and offers to add `~/.sequre/bin` to
your `PATH`. Open a new shell, then check the install:

```bash
sequre --help
```

Next: run [your first program](first-program.md).

## What you need

- **OpenSSL 3** (`libssl` and `libcrypto`). Most systems have it. If Sequre cannot find it, see
  [Troubleshooting](../deployment/troubleshooting.md#openssl-is-not-found).
- **`g++` and zlib's development files**, only for `sequre build`: Codon links a binary with them. `sequre run`
  needs neither.
- **Python 3**, only if your program calls Python code. See [Python interop](../guides/python-interop.md).

There is no separate Codon install.

## Updating

Run the installer again. It downloads and checks both archives before it changes anything, so a failed download
leaves the existing install as it was. It then replaces Codon's and Sequre's own directories in the install and keeps
your other files there.

The installer installs the latest release. The [release notes](../developers/release-notes.md) say what each
release brought, and what is new since the last one.

## Installer options

The installer reads four optional environment variables:

| Variable | Effect |
|---|---|
| `SEQURE_INSTALL_DIR` | Install directory (default `~/.sequre`) |
| `SEQURE_ARCHIVE` | The Sequre archive to install, a URL or a local file (default: the latest release for your platform) |
| `SEQURE_CODON_ARCHIVE` | The Codon archive, a URL or a local file (default: the Codon release the Sequre archive was built for) |
| `SEQURE_UPDATE_PATH` | `yes` or `no`: answers the `PATH` question. Without a terminal to ask on, the installer leaves `PATH` alone and says so |

Every machine of a [distributed run](../tutorials/running-across-machines.md) should use the same install directory:
a built program refers to Sequre's libraries by absolute path.

??? note "Manual install"
    A Sequre archive names the Codon release it was built for in `lib/codon/plugins/sequre/codon-version`. Unpack that
    Codon release first, then Sequre over it:

    ```bash
    PLATFORM=$(uname -s | awk '{print tolower($0)}')-$(uname -m)
    D=$(mktemp -d)
    if curl -fL -o "$D/sequre.tar.gz" \
         https://github.com/0xTCG/sequre/releases/latest/download/sequre-$PLATFORM.tar.gz; then
      if CODON_VERSION=$(tar -xzOf "$D/sequre.tar.gz" lib/codon/plugins/sequre/codon-version 2>/dev/null); then
        mkdir -p $HOME/.sequre &&
          curl -fL https://github.com/exaloop/codon/releases/download/$CODON_VERSION/codon-$PLATFORM.tar.gz \
            | tar zxvf - -C $HOME/.sequre --strip-components=1 &&
          tar zxvf "$D/sequre.tar.gz" -C $HOME/.sequre &&
          export PATH=$HOME/.sequre/bin:$PATH
      else
        echo "This Sequre archive names no Codon release (Sequre v0.1.6 or earlier): use the installer above"
      fi
    fi
    rm -rf "$D"
    ```

    Unpack into an empty directory. Over an earlier install, a manual unpack keeps files of the old release that the
    new one lacks; the installer replaces Codon's and Sequre's directories instead.

## Other ways to install

- [Build from source](../developers/build-from-source.md), natively or in Docker, if you need to change Sequre itself
  or your platform has no release archive.
