#!/usr/bin/env bash
# Run as root on a disposable Linux test host. Never accepts a device or an existing image.
set -eu

probe=$(realpath "${1:?Pass the Linux generation probe}")
user=${2:?Pass an unprivileged account for running the probe}
test "$(id -u "$user")" -ne 0
test -f "$probe" && test -x "$probe"

unshare --mount --propagation private bash -eu -s -- "$probe" "$user" <<'SCRIPT'
probe=$1
user=$2
work=$(mktemp -d /tmp/inferrt-ext4.XXXXXXXX)
cd "$work"
chmod 711 .
umask 077
mkdir volume
cleanup() {
    if mountpoint -q volume; then umount volume; fi
    rm -f live.img replay.img
    rmdir volume
    cd /
    rmdir "$work"
}
trap cleanup EXIT

run_probe() (
    cd volume
    runuser -u "$user" -- "$probe" "sync-$1"
)

for phase in first before renamed after; do
    truncate -s 32M live.img
    mkfs.ext4 -q -E lazy_itable_init=0,lazy_journal_init=0 live.img
    mount -o loop,nodev,nosuid,noexec,commit=60 live.img volume
    chown "$user" volume
    if [[ $phase != first ]]; then run_probe init; fi
    sync -f volume
    status=0
    run_probe "$phase" || status=$?
    if [[ $status != 75 ]]; then
        echo "Unexpected exit $status at $phase" >&2
        exit 1
    fi

    # Capture the backing image before clean unmount can flush pending metadata.
    cp --reflink=never live.img replay.img
    umount volume
    mount -o loop,nodev,nosuid,noexec replay.img volume
    case "$phase" in
        before) expected=old ;;
        renamed) expected=either ;;
        first|after) expected=new ;;
    esac
    run_probe "$expected"
    umount volume
    e2fsck -fn replay.img
    echo "Recovered and republished at $phase"
    rm live.img replay.img
done
SCRIPT
