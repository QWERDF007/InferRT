#!/usr/bin/env bash
set -eu

probe=$(realpath "${1:?Pass the path to inferrt_generation_probe}")
test -f "$probe" && test -x "$probe" || { echo "Cannot execute $probe" >&2; exit 1; }
script=$(realpath "$(dirname "$0")/generation_recovery.cmake")
work=$(mktemp -d)
trap 'rmdir "$work"' EXIT

# The mount disappears with the namespace, including on test failure.
unshare --user --map-root-user --mount --propagation private bash -ec '
    mount -t tmpfs -o size=1M tmpfs "$1"
    cd "$1"
    cmake "-DPROBE=$2" -DDISK_FULL=ON -DSYNC_TEST=ON -P "$3"
' bash "$work" "$probe" "$script"
