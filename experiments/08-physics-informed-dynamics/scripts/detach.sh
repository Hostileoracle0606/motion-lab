#!/bin/sh
# Run a command in its own session so it survives the launching shell.
# Usage: detach.sh <logfile> <command...>; writes <logfile>.exit on completion.
log="$1"; shift
perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' -- sh -c '"$@" > "$0" 2>&1; echo $? > "$0.exit"' "$log" "$@" < /dev/null &
