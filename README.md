# Dux Search (dsearch)

<img src="docs/screenshots/search.png" alt="File results from dsearch in the DMS launcher" width="460">

[![Documentation](https://img.shields.io/badge/docs-duxlabs.dev-9ccbfb?style=for-the-badge&labelColor=101418)](https://duxlabs.dev/docs/dsearch)
[![GitHub stars](https://img.shields.io/github/stars/duxlabs-dev/dux-search?style=for-the-badge&labelColor=101418&color=ffd700)](https://github.com/duxlabs-dev/dux-search/stargazers)
[![GitHub release](https://img.shields.io/github/v/release/duxlabs-dev/dux-search?style=for-the-badge&labelColor=101418&color=9ccbfb)](https://github.com/duxlabs-dev/dux-search/releases)
[![AUR version (git)](https://img.shields.io/aur/version/dux-search-git?style=for-the-badge&labelColor=101418&color=9ccbfb&label=AUR%20(git))](https://aur.archlinux.org/packages/dux-search-git)
[![GitHub License](https://img.shields.io/github/license/duxlabs-dev/dux-search?style=for-the-badge&labelColor=101418&color=b9c8da)](https://github.com/duxlabs-dev/dux-search/blob/master/LICENSE)

Indexed filesystem search from Dux Labs

This is where the file results in the DMS launcher come from. `dsearch` keeps an index on disk and watches for changes, so each keystroke doesn't mean another walk through your home directory.

You can use it from a terminal or your own launcher too.

## Install

Install [the package for your distro](https://duxlabs.dev/docs/dsearch/installation) or download `dsearch` for Linux or FreeBSD from [Releases](https://github.com/duxlabs-dev/dux-search/releases).

### Dependencies

With Go 1.26 or newer, you can also install from source.

```sh
go install github.com/duxlabs-dev/dux-search/cmd/dsearch@master
```

## Usage

### CLI

If the service isn't already running, start `dsearch serve` in a terminal or add it to your session startup. With the indexer running, try these in another terminal.

```sh
dsearch search '*.md'
dsearch search 'README' --field filename --json
dsearch search '*' --ext .jpg --sort exif_date --desc
```

The last one sorts photos by the date they were taken. Give the first indexing pass time to finish. See [config.example.toml](config.example.toml) for which folders and file contents to index in `~/.config/dsearch/config.toml`.

## API

The CLI uses a Unix socket. Leave HTTP off unless you need it. `dsearch serve --http` exposes an unauthenticated API to other local users. Its docs are at `127.0.0.1:43654/docs` while it's running.

## Contributing

Questions and bug reports go in [Issues](https://github.com/duxlabs-dev/dux-search/issues). Search fixes are welcome as PRs. For a missed result, include a sample file name, the query and the relevant part of your config.

## License

[MIT](LICENSE) · Copyright © 2025–2027 Dux Labs
