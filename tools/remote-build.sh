#!/usr/bin/env bash
# =============================================================================
# tools/remote-build.sh — build & push runpod-workers images on a Hetzner
# build server straight from your laptop. No Hetzner console, no manual SSH.
#
# There is no always-on box. With HCLOUD_TOKEN in .env, `build` creates a
# server through the Hetzner Cloud API, builds on it, and the server deletes
# itself once nothing uses it at the end of an hour that is already paid for.
#
#   ./tools/remote-build.sh                   pick a target from a menu
#   ./tools/remote-build.sh wan-animate       build + push one model
#   ./tools/remote-build.sh base | all        rebuild base / everything
#   ./tools/remote-build.sh logs              reattach to the live log
#   ./tools/remote-build.sh status | stop     inspect / cancel the running build
#   ./tools/remote-build.sh destroy           delete the build server right now
#
# Host + credentials come from <repo>/.env (copy .env.example). The LOCAL
# checkout's build.sh is shipped to the box and run there in a detached
# session, so the build survives Ctrl-C, laptop sleep and dropped Wi-Fi.
# Secrets travel over the SSH channel into a 0600 tmpfs file that the remote
# wrapper sources and deletes before the build starts — never argv, never
# shell history, never on disk. See --help for all commands and options.
#
# Must stay bash 3.2 compatible (macOS /bin/bash).
# =============================================================================
set -euo pipefail

# --- askpass mode: OpenSSH re-invokes this script to obtain the password ----
# (SSH_ASKPASS_REQUIRE=force, OpenSSH >= 8.4; no sshpass needed.)
if [ -n "${RPW_ASKPASS_MODE:-}" ]; then
    case "${1:-}" in
        *"(yes/no"*) echo yes ;;
        *) printf '%s\n' "${RPW_ASKPASS_SECRET:-}" ;;
    esac
    exit 0
fi

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
REPO="$(cd "$(dirname "$SELF")/.." && pwd)"
PROG="tools/remote-build.sh"

if [ -t 2 ]; then
    C_B=$'\033[1m'; C_R=$'\033[31m'; C_G=$'\033[32m'; C_Y=$'\033[33m'; C_0=$'\033[0m'
else
    C_B=""; C_R=""; C_G=""; C_Y=""; C_0=""
fi
info() { printf '%s==>%s %s\n' "$C_B" "$C_0" "$*" >&2; }
note() { printf '    %s\n' "$*" >&2; }
warn() { printf '%sWARNING:%s %s\n' "$C_Y" "$C_0" "$*" >&2; }
die()  { printf '%sERROR:%s %s\n' "$C_R" "$C_0" "$1" >&2; exit "${2:-1}"; }

usage() {
    cat <<EOF
Usage: $PROG [options] [command] [args]

Build runpod-workers images on a Hetzner build server from your laptop. Reads
all secrets from <repo>/.env (see .env.example).

With HCLOUD_TOKEN set, the server is on demand: 'build' creates it, and it
deletes itself when nothing uses it at the end of an hour that is already paid
for (Hetzner bills every started hour in full). Builds that follow within that
hour reuse it. Without HCLOUD_TOKEN, or with --host, a fixed box is used.

Commands:
  build [TARGET]     preflight, start the build detached, stream the log (default)
  start [TARGET]     start the build detached and return immediately
  logs | attach      stream the current (or last) build log; Ctrl-C only detaches
  status             what is running, since when, last log lines, disk free
  stop [--force]     cancel the running build (TERM; KILL with --force)
  preflight          check connection, remote tools, disk, and whether a build runs
  models             list build targets
  ssh [CMD...]       shell (or one command) on the box, credentials handled for you
  setup [PUBKEY]     install your SSH public key on the box (fixed box only)
  hold [HOURS]       on demand: keep the server for manual work (default 2; 0 releases)
  destroy            on demand: delete the build server now (--force while a build runs)

TARGET is base, all, or a model directory name (see 'models'). A bare TARGET as
the first argument means 'build TARGET'. With no TARGET you get a menu.

Options:
  --env-file PATH        credentials file (default: <repo>/.env)
  --host H               use this fixed box instead of an on-demand server
  --port P               override HETZNER_PORT      --user U    override HETZNER_USER
  --branch B             branch the box clones and builds (default: your current branch)
  --no-push              build only, do not push (NO_PUSH=1)
  --base-tag T           pin the base image tag (BASE_TAG)
  --namespace NS         Docker Hub namespace (IMAGE_NAMESPACE)
  --comfyui-version V    ComfyUI version for base builds (COMFYUI_VERSION)
  --dry-run              run the whole pipeline, but the box only echoes and sleeps
  --dry-run-seconds N    how long the dry run pretends to build (default 10)
  --no-watch             with build: same as start
  --force                with stop: SIGKILL if TERM does not work within 30 s;
                         with destroy: delete even while a build is running
  --reset-hostkey        forget the box's SSH host key first (after a reinstall/rescue)
  -y, --yes              skip the confirmation prompt
  -h, --help             this help

.env keys: HCLOUD_TOKEN HCLOUD_SERVER_TYPE HCLOUD_LOCATION HCLOUD_IMAGE HCLOUD_MAX_HOURS
           HETZNER_HOST HETZNER_PORT HETZNER_USER HETZNER_PASSWORD HETZNER_SSH_KEY
           DOCKERHUB_USERNAME DOCKERHUB_TOKEN HUGGINGFACE_ACCESS_TOKEN CIVITAI_TOKEN
           BRANCH IMAGE_NAMESPACE BASE_TAG COMFYUI_VERSION NO_PUSH REPO_URL
EOF
}

# =============================================================================
# Config
# =============================================================================
KNOWN_KEYS="HCLOUD_TOKEN HCLOUD_SERVER_TYPE HCLOUD_LOCATION HCLOUD_IMAGE HCLOUD_MAX_HOURS \
HETZNER_HOST HETZNER_PORT HETZNER_USER HETZNER_PASSWORD HETZNER_SSH_KEY \
DOCKERHUB_USERNAME DOCKERHUB_TOKEN HUGGINGFACE_ACCESS_TOKEN CIVITAI_TOKEN \
BRANCH IMAGE_NAMESPACE BASE_TAG COMFYUI_VERSION NO_PUSH REPO_URL"
# Forwarded to the box (as a 0600 tmpfs env file the runner sources + deletes).
FORWARD_KEYS="RPW_RUN_ID RPW_DRY_RUN MODEL BRANCH REPO_URL IMAGE_NAMESPACE BASE_TAG \
COMFYUI_VERSION NO_PUSH DOCKERHUB_USERNAME DOCKERHUB_TOKEN HUGGINGFACE_ACCESS_TOKEN CIVITAI_TOKEN"

# Start every known key from the process environment (or empty). Precedence:
# CLI flag > process env > .env file.
for k in $KNOWN_KEYS; do eval "$k=\"\${$k:-}\""; done
MODEL=""; RPW_RUN_ID=""; RPW_DRY_RUN=""

is_known_key() { case " $KNOWN_KEYS " in *" $1 "*) return 0 ;; esac; return 1; }
var() { eval "printf '%s' \"\${$1:-}\""; }

# KEY=VALUE parser (no `source`, so $ and backticks in tokens are never expanded).
# Lines: optional 'export ', '#' comments, values optionally "quoted"/'quoted'.
load_env_file() {
    local f="$1" line key val perms
    [ -f "$f" ] || return 0
    perms="$(stat -f '%Lp' "$f" 2>/dev/null || stat -c '%a' "$f" 2>/dev/null || echo "")"
    case "$perms" in ""|*00) ;; *) warn "$f is mode $perms and holds secrets; run: chmod 600 $f" ;; esac
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line#"${line%%[![:space:]]*}"}"
        case "$line" in ''|'#'*) continue ;; esac
        line="${line#export }"
        case "$line" in *=*) ;; *) warn "$f: ignoring line without '=': ${line%% *}"; continue ;; esac
        key="${line%%=*}"; val="${line#*=}"
        key="${key%"${key##*[![:space:]]}"}"
        case "$key" in ''|*[!A-Za-z0-9_]*) warn "$f: ignoring malformed key '$key'"; continue ;; esac
        val="${val%"${val##*[![:space:]]}"}"
        val="${val#"${val%%[![:space:]]*}"}"
        case "$val" in
            \"*\") val="${val#\"}"; val="${val%\"}" ;;
            \'*\') val="${val#\'}"; val="${val%\'}" ;;
        esac
        if ! is_known_key "$key"; then warn "$f: unknown key '$key' ignored"; continue; fi
        if [ -z "$(var "$key")" ]; then eval "$key=\$val"; fi
    done < "$f"
}

# =============================================================================
# Targets
# =============================================================================
list_targets() {
    echo base; echo all
    local d
    for d in "$REPO"/models/*/; do [ -f "$d/model.yaml" ] && basename "$d"; done
    for d in "$REPO"/trainers/*/; do [ -f "$d/Dockerfile" ] && basename "$d"; done
    return 0
}
is_target() { local t; for t in $(list_targets); do [ "$t" = "$1" ] && return 0; done; return 1; }

choose_target() {
    [ -t 0 ] || die "no TARGET given and stdin is not a terminal (pass one: $PROG build <target>)" 2
    local targets=() t x
    for t in $(list_targets); do targets+=("$t"); done
    printf '%sSelect a build target%s (number or name, Ctrl-D to abort):\n' "$C_B" "$C_0" >&2
    PS3="Target [1-${#targets[@]}]: "
    select t in "${targets[@]}"; do
        if [ -n "$t" ]; then MODEL="$t"; break; fi
        for x in "${targets[@]}"; do
            if [ "$REPLY" = "$x" ]; then MODEL="$x"; break 2; fi
        done
        echo "invalid choice: $REPLY" >&2
    done
    echo >&2
    [ -n "$MODEL" ] || die "no target selected" 2
}

# =============================================================================
# SSH plumbing
# =============================================================================
SSH_OPTS=()
AUTH_MODE=""

setup_ssh() {
    [ -n "$HETZNER_HOST" ] || die "HETZNER_HOST is not set (put it in $ENV_FILE or pass --host)" 2
    mkdir -p "$HOME/.ssh"; chmod 700 "$HOME/.ssh" 2>/dev/null || true
    SSH_OPTS=(
        -p "$HETZNER_PORT"
        -o ConnectTimeout=15
        -o ServerAliveInterval=15
        -o ServerAliveCountMax=4
        -o LogLevel=ERROR
        -o ControlMaster=auto
        -o ControlPath="$HOME/.ssh/rpw-%C"
        -o ControlPersist=600
    )
    if [ -n "$ONDEMAND" ]; then
        # The server's host key was generated here and pinned when it was created.
        SSH_OPTS+=(-o StrictHostKeyChecking=yes -o UserKnownHostsFile="$OD_KNOWN_HOSTS" -o GlobalKnownHostsFile=/dev/null)
    else
        SSH_OPTS+=(-o StrictHostKeyChecking=accept-new)
    fi
    if [ -n "$HETZNER_SSH_KEY" ]; then
        local key="${HETZNER_SSH_KEY/#\~/$HOME}"
        [ -r "$key" ] || die "HETZNER_SSH_KEY=$HETZNER_SSH_KEY is not readable" 2
        SSH_OPTS+=(-i "$key" -o IdentitiesOnly=yes -o BatchMode=yes)
        AUTH_MODE="key $key"
    elif [ -n "$HETZNER_PASSWORD" ]; then
        [ -x "$SELF" ] || die "$SELF must be executable for password auth (run: chmod +x $SELF)" 2
        SSH_OPTS+=(-o PreferredAuthentications=password,keyboard-interactive
                   -o PubkeyAuthentication=no -o NumberOfPasswordPrompts=1)
        AUTH_MODE="password from $ENV_FILE"
    else
        die "set HETZNER_PASSWORD or HETZNER_SSH_KEY in $ENV_FILE" 2
    fi
}

# ssh to the box. The password is handed to OpenSSH through the askpass hook,
# scoped to this one invocation (never exported globally, never in argv).
rssh() {
    if [ -n "$HETZNER_SSH_KEY" ]; then
        ssh "${SSH_OPTS[@]}" "$HETZNER_USER@$HETZNER_HOST" "$@"
    else
        SSH_ASKPASS="$SELF" SSH_ASKPASS_REQUIRE=force RPW_ASKPASS_MODE=1 \
        RPW_ASKPASS_SECRET="$HETZNER_PASSWORD" \
            ssh "${SSH_OPTS[@]}" "$HETZNER_USER@$HETZNER_HOST" "$@"
    fi
}

explain_ssh_error() {
    local rc="$1" err="$2"
    [ -z "$err" ] || printf '%s\n' "$err" >&2
    case "$err" in
        *"HOST IDENTIFICATION HAS CHANGED"*|*"Host key verification failed"*)
            die "the SSH host key of $HETZNER_HOST changed (reinstalled or rescued box?). If that is expected, rerun with --reset-hostkey" ;;
        *"Permission denied"*)
            if [ -n "$HETZNER_SSH_KEY" ]; then
                die "$HETZNER_HOST rejected the key $HETZNER_SSH_KEY. Check the box's ~/.ssh/authorized_keys"
            else
                die "$HETZNER_HOST rejected the password. Check HETZNER_PASSWORD in $ENV_FILE. If the message lists only 'publickey', password login is disabled on the box: set HETZNER_SSH_KEY=~/.ssh/id_ed25519 instead"
            fi ;;
        *"Connection refused"*|*"timed out"*|*"No route to host"*|*"Could not resolve"*|*"Network is unreachable"*)
            die "cannot reach $HETZNER_HOST:$HETZNER_PORT. Is the server up and HETZNER_HOST/HETZNER_PORT right?" ;;
        *)  die "ssh to $HETZNER_USER@$HETZNER_HOST failed (exit $rc)" ;;
    esac
}

# Run a remote bash script given on stdin. stdout -> $REMOTE_OUT. An ssh-level
# failure (255) is explained and fatal; the script's own exit code is returned.
REMOTE_OUT=""
remote_capture() {
    local err rc=0
    err="$(mktemp)"
    REMOTE_OUT="$(rssh bash -s 2>"$err")" || rc=$?
    if [ "$rc" -eq 255 ]; then explain_ssh_error "$rc" "$(cat "$err")"; fi
    [ -s "$err" ] && cat "$err" >&2
    rm -f "$err"
    return "$rc"
}

field() { printf '%s\n' "$1" | sed -n "s/^$2=//p" | head -n 1; }

reset_hostkey() {
    ssh-keygen -R "$HETZNER_HOST" >/dev/null 2>&1 || true
    ssh-keygen -R "[$HETZNER_HOST]:$HETZNER_PORT" >/dev/null 2>&1 || true
    ssh -o ControlPath="$HOME/.ssh/rpw-%C" -p "$HETZNER_PORT" -O exit \
        "$HETZNER_USER@$HETZNER_HOST" >/dev/null 2>&1 || true
    info "Forgot the SSH host key for $HETZNER_HOST (it will be re-accepted on the next connection)."
}

# =============================================================================
# On-demand build server (Hetzner Cloud)
# =============================================================================
# Hetzner bills every started hour in full and keeps billing a powered-off
# server, so the only way to stop paying is to delete it. The server therefore
# deletes itself (a small watchdog calls the API with a token kept in a
# root-only tmpfs file) once nothing uses it at minute 50 of an hour counted
# from its creation. "Uses it" = a build holds the lock, a command or shell is
# running over ssh, or `hold` was set. tools/hcloud_ondemand.py does the API
# calls; these functions drive it and point the ssh plumbing at the server.
ONDEMAND=""
OD_ID=""; OD_NAME=""; OD_CREATED=""; OD_AGE_MIN=""; OD_TYPE=""; OD_LOCATION=""
OD_ALLOW_UNKNOWN=""; OD_UNKNOWN_HOST=""
OD_KEY="$HOME/.ssh/rpw_build_ed25519"
OD_KNOWN_HOSTS="$HOME/.ssh/rpw_build_known_hosts"
LOCAL_LOGS="$HOME/.runpod-workers-remote/logs"

od_helper() {   # the token reaches the helper through its environment, never argv
    command -v python3 >/dev/null 2>&1 || die "python3 is required for the on-demand build server" 2
    HCLOUD_TOKEN="$HCLOUD_TOKEN" HCLOUD_SERVER_TYPE="$HCLOUD_SERVER_TYPE" HCLOUD_LOCATION="$HCLOUD_LOCATION" \
    HCLOUD_IMAGE="$HCLOUD_IMAGE" RPW_SSH_KEY="$OD_KEY" RPW_KNOWN_HOSTS="$OD_KNOWN_HOSTS" \
        python3 "$REPO/tools/hcloud_ondemand.py" "$@"
}

od_adopt() {   # $1 = helper output; aim ssh at that server
    OD_ID="$(field "$1" id)"; OD_NAME="$(field "$1" name)"; OD_CREATED="$(field "$1" created)"
    OD_AGE_MIN="$(field "$1" age_min)"; OD_TYPE="$(field "$1" type)"; OD_LOCATION="$(field "$1" location)"
    HETZNER_HOST="$(field "$1" ip)"; HETZNER_USER=root; HETZNER_PORT=22
    HETZNER_SSH_KEY="$OD_KEY"; HETZNER_PASSWORD=""
    [ -n "$OD_ID" ] && [ -n "$HETZNER_HOST" ] || return 1
    if ! { [ -r "$OD_KNOWN_HOSTS" ] && grep -q "^$HETZNER_HOST " "$OD_KNOWN_HOSTS"; }; then
        [ -n "$OD_ALLOW_UNKNOWN" ] || die "build server $OD_NAME exists, but this machine has no record of its SSH host key ($OD_KNOWN_HOSTS), so it was created elsewhere. Delete it with: $PROG destroy --force"
        OD_UNKNOWN_HOST=1
    fi
    setup_ssh
}

od_find() {   # adopt the existing build server; returns 1 when there is none
    local out
    out="$(od_helper find)" || die "could not query the Hetzner Cloud API (is HCLOUD_TOKEN in $ENV_FILE valid?)"
    [ -n "$(field "$out" id)" ] || return 1
    od_adopt "$out"
}

# The script streamed to the new server: stores the API token where only root
# can read it, installs the self-delete watchdog and waits for cloud-init
# (which installs Docker) to finish. Safe to run again.
generate_provision_script() {
    printf 'OD_ID=%q\nOD_CREATED=%q\nOD_MAX_HOURS=%q\nOD_TOKEN=%q\n' \
        "$OD_ID" "$OD_CREATED" "$HCLOUD_MAX_HOURS" "$HCLOUD_TOKEN"
    cat <<'PROVISION'
set -u; umask 077
RUN=/run/rpw
if [ -e "$RUN/armed" ] && systemctl is-active --quiet rpw-watchdog; then echo "__RPW_ARMED__ already"; exit 0; fi
mkdir -p "$RUN" "$HOME/.runpod-workers-remote/logs"
printf 'header = "Authorization: Bearer %s"\n' "$OD_TOKEN" > "$RUN/curlrc"
printf '%s\n' "$OD_ID" > "$RUN/server_id"
printf '%s\n' "$OD_CREATED" > "$RUN/created"
printf '%s\n' "$OD_MAX_HOURS" > "$RUN/max_hours"
cat > /usr/local/sbin/rpw-watchdog <<'WATCHDOG'
#!/usr/bin/env bash
# Installed by tools/remote-build.sh. Deletes this build server through the
# Hetzner Cloud API once nothing uses it at the end of an hour that is already
# paid for, or when it is older than the hard limit.
RUN=/run/rpw; RPW=/root/.runpod-workers-remote
ID="$(cat "$RUN/server_id")"; CREATED="$(cat "$RUN/created")"; MAXH="$(cat "$RUN/max_hours")"
delete_self() {
    echo "rpw-watchdog: deleting server $ID: $1"
    local i=0 code
    while [ "$i" -lt 10 ]; do
        code="$(curl -sS -m 30 -o /dev/null -w '%{http_code}' -X DELETE -K "$RUN/curlrc" \
            "https://api.hetzner.cloud/v1/servers/$ID" 2>/dev/null)"
        case "$code" in 2*) sleep 300 ;; esac     # accepted: we disappear during this sleep
        i=$((i + 1)); sleep 30
    done
    # The API would not delete us. Stop running; remote-build.sh deletes a
    # powered-off build server the next time it is used.
    poweroff
}
in_use() {
    flock -n "$RPW/lock" true 2>/dev/null || return 0                    # a build is running
    [ "$(cat "$RUN/hold" 2>/dev/null || echo 0)" -gt "$now" ] 2>/dev/null && return 0   # `hold`
    local p
    for p in $(pgrep -f '^sshd(-session)?: root@' 2>/dev/null); do      # a command over ssh
        pgrep -P "$p" >/dev/null 2>&1 && return 0
    done
    pgrep -x docker >/dev/null 2>&1 && return 0                          # a docker build/push/pull left in the background
    pgrep -x crane >/dev/null 2>&1 && return 0
    return 1
}
idle_since=""
while sleep 20; do
    now="$(date +%s)"; age=$(( now - CREATED ))
    [ "$age" -lt $(( MAXH * 3600 )) ] || delete_self "older than ${MAXH} h"
    if in_use; then idle_since=""; continue; fi
    [ -n "$idle_since" ] || idle_since="$now"
    if [ $(( (age / 60) % 60 )) -ge 50 ] && [ $(( now - idle_since )) -ge 90 ]; then
        delete_self "idle at the end of a paid hour"
    fi
done
WATCHDOG
chmod 700 /usr/local/sbin/rpw-watchdog
systemctl stop rpw-watchdog >/dev/null 2>&1; systemctl reset-failed rpw-watchdog >/dev/null 2>&1
systemd-run --quiet --unit=rpw-watchdog --description="runpod-workers build server self-delete" \
    -p Restart=always -p RestartSec=10 /usr/local/sbin/rpw-watchdog || { echo __RPW_ARM_FAILED__; exit 1; }
touch "$RUN/armed"
cloud-init status --wait >/dev/null 2>&1 || true
# Build steps have no business reading this server's cloud-init data.
iptables -C DOCKER-USER -d 169.254.169.254 -j DROP 2>/dev/null \
    || iptables -I DOCKER-USER -d 169.254.169.254 -j DROP 2>/dev/null || true
echo "__RPW_ARMED__ new"
PROVISION
}

od_ready() {   # wait for ssh, then make sure the self-delete watchdog is armed ($1=quiet on reuse)
    local i=0
    [ -n "${1:-}" ] || info "Waiting for $OD_NAME ($HETZNER_HOST) to accept SSH..."
    until rssh true >/dev/null 2>&1; do
        i=$((i + 1))
        [ "$i" -lt 48 ] || die "$OD_NAME did not accept SSH with the expected host key within 6 minutes. Delete it with: $PROG destroy --force"
        sleep 5
    done
    [ -n "${1:-}" ] || info "Arming the self-delete watchdog and waiting for the server's first-boot setup..."
    remote_capture < <(generate_provision_script) || die "could not set up $OD_NAME. Delete it with: $PROG destroy --force"
    case "$REMOTE_OUT" in *__RPW_ARMED__*) ;; *) die "could not arm the self-delete watchdog on $OD_NAME. Delete it with: $PROG destroy --force" ;; esac
}

od_create() {
    local out
    info "Creating the build server ($HCLOUD_SERVER_TYPE; first choice of location: ${HCLOUD_LOCATION%%,*})..."
    out="$(od_helper ensure)" || die "could not create the build server"
    od_adopt "$out" || die "the Hetzner Cloud API returned no usable server"
    note "server:  $OD_NAME, $OD_TYPE in $OD_LOCATION, $HETZNER_HOST"
    od_ready
}

od_describe() {   # one line about the adopted server
    printf '%s (%s in %s), up %s min; deletes itself when unused at minute 50 of each hour' \
        "$OD_NAME" "$OD_TYPE" "$OD_LOCATION" "$OD_AGE_MIN"
}

cmd_destroy() {
    OD_ALLOW_UNKNOWN=1
    if ! od_find; then note "no build server exists."; return 0; fi
    if [ -z "$FORCE" ]; then
        [ -z "$OD_UNKNOWN_HOST" ] || die "cannot check whether $OD_NAME is building (it was created from another machine). Pass --force to delete it anyway" 3
        [ "$(remote_state)" != running ] || die "a build is running on $OD_NAME. Cancel it first ($PROG stop) or pass --force" 3
    fi
    od_helper delete "$OD_ID" >/dev/null || die "could not delete $OD_NAME"
    note "deleted $OD_NAME."
}

cmd_hold() {
    local hours="${ARGS[0]:-2}"
    case "$hours" in ''|*[!0-9]*) die "hold takes a whole number of hours (0 releases the hold)" 2 ;; esac
    remote_capture <<EOF || die "could not set the hold on $OD_NAME"
if [ "$hours" = 0 ]; then rm -f /run/rpw/hold; else echo \$(( \$(date +%s) + $hours * 3600 )) > /run/rpw/hold; fi
EOF
    if [ "$hours" = 0 ]; then note "hold released; $OD_NAME deletes itself when unused at minute 50 of the hour."
    else note "$OD_NAME is kept for $hours h (never past the $HCLOUD_MAX_HOURS h limit). Release with: $PROG hold 0"; fi
}

# =============================================================================
# Branch checks (the box clones origin/$BRANCH; build.sh itself comes from here)
# =============================================================================
BRANCH_WARNINGS=()

resolve_branch() {
    if [ -z "$BRANCH" ]; then
        BRANCH="$(git -C "$REPO" branch --show-current 2>/dev/null || true)"
        [ -n "$BRANCH" ] || BRANCH=main
    fi
}

check_branch() {
    if ! git -C "$REPO" fetch -q origin "refs/heads/$BRANCH" 2>/dev/null; then
        die "branch '$BRANCH' does not exist on origin (push it first, or pass --branch main)" 2
    fi
    local local_branch ahead
    local_branch="$(git -C "$REPO" branch --show-current 2>/dev/null || true)"
    if [ "$local_branch" = "$BRANCH" ]; then
        ahead="$(git -C "$REPO" rev-list --count FETCH_HEAD..HEAD 2>/dev/null || echo 0)"
        [ "$ahead" = "0" ] || BRANCH_WARNINGS+=("local $BRANCH is $ahead commit(s) ahead of origin/$BRANCH; push first or the box builds the older commit")
        [ -z "$(git -C "$REPO" status --porcelain -- models base schema trainers 2>/dev/null)" ] \
            || BRANCH_WARNINGS+=("uncommitted changes under models/, base/, schema/ or trainers/ are NOT built (the box clones origin/$BRANCH)")
    fi
    git -C "$REPO" diff --quiet HEAD -- build.sh 2>/dev/null \
        || BRANCH_WARNINGS+=("build.sh has local modifications; the box will run this modified copy")
    case "$MODEL" in
        base|all) ;;
        *) git -C "$REPO" cat-file -e "FETCH_HEAD:models/$MODEL/model.yaml" 2>/dev/null \
            || git -C "$REPO" cat-file -e "FETCH_HEAD:trainers/$MODEL/Dockerfile" 2>/dev/null \
            || BRANCH_WARNINGS+=("neither models/$MODEL/model.yaml nor trainers/$MODEL/Dockerfile is on origin/$BRANCH; the build will fail on the box") ;;
    esac
}

# =============================================================================
# Preflight
# =============================================================================
PRE_STATE=""; PRE_META=""

run_preflight() {
    info "Connecting to $HETZNER_USER@$HETZNER_HOST:$HETZNER_PORT ($AUTH_MODE)..."
    remote_capture <<'EOF' || die "preflight failed on $HETZNER_HOST"
set -u
RPW="$HOME/.runpod-workers-remote"; mkdir -p "$RPW/logs"
missing=""
for t in git curl flock setsid tail df python3; do
    command -v "$t" >/dev/null 2>&1 || missing="$missing $t"
done
# Need tail -F/--pid (GNU coreutils or the uutils rewrite on Ubuntu >= 25.10).
tail --help 2>&1 | grep -q -- '--pid' || missing="$missing tail(--pid)"
py=""
python3 -c 'import yaml' 2>/dev/null || py="$py python3-yaml"
python3 -c 'import jsonschema' 2>/dev/null || py="$py python3-jsonschema"
if [ -n "$py" ] && command -v apt-get >/dev/null 2>&1; then
    echo "installing=$py"
    export DEBIAN_FRONTEND=noninteractive
    apt-get install -y -q $py </dev/null >/dev/null 2>&1 \
        || { apt-get update -q </dev/null >/dev/null 2>&1; apt-get install -y -q $py </dev/null >/dev/null 2>&1; } \
        || true
    py=""
    python3 -c 'import yaml' 2>/dev/null || py="$py python3-yaml"
    python3 -c 'import jsonschema' 2>/dev/null || py="$py python3-jsonschema"
fi
[ -z "$py" ] || missing="$missing$py"
echo "missing=${missing# }"
echo "os=$( { . /etc/os-release 2>/dev/null && printf '%s' "$PRETTY_NAME"; } || uname -s)"
echo "kernel=$(uname -r)"
echo "uptime=$(uptime -p 2>/dev/null || uptime 2>/dev/null || echo "uptime n/a")"
echo "docker=$(docker --version 2>/dev/null || echo 'not installed (build.sh installs it)')"
echo "disk=$( { df -h /var/lib/docker 2>/dev/null || df -h /; } | awk 'NR==2{print $4" free of "$2" ("$5" used) on "$6}')"
if flock -n "$RPW/lock" true 2>/dev/null; then
    echo "state=idle"
else
    echo "state=busy"
    tr '\n' ' ' < "$RPW/build.meta" 2>/dev/null | sed 's/^/meta=/'; echo
fi
EOF
    local out="$REMOTE_OUT" missing installing
    note "box:     $(field "$out" os) ($(field "$out" kernel)), $(field "$out" uptime)"
    note "docker:  $(field "$out" docker)"
    note "disk:    $(field "$out" disk)"
    installing="$(field "$out" installing)"
    [ -z "$installing" ] || note "installed missing python packages:$installing"
    missing="$(field "$out" missing)"
    [ -z "$missing" ] || die "the box is missing required tools: $missing  (install them with: $PROG ssh apt-get install -y ...)"
    PRE_STATE="$(field "$out" state)"
    PRE_META="$(field "$out" meta)"
    if [ "$PRE_STATE" = busy ]; then
        note "state:   ${C_Y}a build is RUNNING${C_0} ($PRE_META)"
    else
        note "state:   idle"
    fi
}

# =============================================================================
# Start: ship build.sh + runner + secrets over stdin, launch detached
# =============================================================================

# The wrapper that runs detached on the box. Sources the tmpfs env file,
# deletes it, records its process group (what `stop` kills and `tail --pid`
# follows), runs build.sh and writes the exit sentinel.
emit_runner() {
    cat <<'RUNNER'
#!/usr/bin/env bash
# AUTO-GENERATED by tools/remote-build.sh — detached build wrapper. Do not edit.
set -uo pipefail     # no -e on purpose: build.sh's exit code must be captured
ENVF="$1"
RPW="$HOME/.runpod-workers-remote"
trap 'rm -f "$ENVF"' EXIT
set -a; . "$ENVF"; set +a
rm -f "$ENVF"
export BUILDKIT_PROGRESS=plain DOCKER_CLI_HINTS=false
pgid="$(sed 's/^.*) //' "/proc/$$/stat" 2>/dev/null | cut -d' ' -f3)"
[ -n "$pgid" ] || pgid="$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')"
printf '%s\n' "$pgid" > "$RPW/build.pid"
printf 'run_id=%s\nmodel=%s\nbranch=%s\nstarted=%s\npgid=%s\n' \
    "${RPW_RUN_ID:-?}" "${MODEL:-?}" "${BRANCH:-main}" "$(date -u +%s)" "$pgid" > "$RPW/build.meta"
echo "__RPW_START__ run=${RPW_RUN_ID:-?} model=${MODEL:-?} branch=${BRANCH:-main} host=${HOSTNAME:-?} pgid=${pgid} epoch=$(date -u +%s) at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
if [ -n "${RPW_DRY_RUN:-}" ]; then
    echo "[dry-run] would run build.sh with MODEL=${MODEL:-?} BRANCH=${BRANCH:-main} NO_PUSH=${NO_PUSH:-} IMAGE_NAMESPACE=${IMAGE_NAMESPACE:-} BASE_TAG=${BASE_TAG:-}"
    echo "[dry-run] secrets received:${DOCKERHUB_TOKEN:+ dockerhub}${HUGGINGFACE_ACCESS_TOKEN:+ huggingface}${CIVITAI_TOKEN:+ civitai}"
    i=0
    while [ "$i" -lt "${RPW_DRY_RUN}" ]; do
        i=$((i + 1)); echo "[dry-run] tick $i/${RPW_DRY_RUN}"; sleep 1
    done
    rc=0
else
    bash "$RPW/build.sh"
    rc=$?
    docker logout >/dev/null 2>&1 || true
fi
echo "__RPW_EXIT__=${rc}"
rm -f "$RPW/build.pid"
exit "$rc"
RUNNER
}

# Emits the launcher script that is streamed to `bash -s` on the box. Only
# generated identifiers (hex delimiter, run id) are interpolated; every token
# is inside a single-quoted heredoc, and values are %q-quoted for `source`.
generate_start_script() {
    local d k v
    d="RPW$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')"
    cat <<'PART1'
set -u; umask 077
RPW="$HOME/.runpod-workers-remote"
mkdir -p "$RPW/logs" /dev/shm/rpw || exit 1
flock -n "$RPW/lock" true 2>/dev/null || { echo __RPW_BUSY__; exit 3; }
PART1
    printf 'cat > "$RPW/build.sh" <<'"'"'%sA'"'"'\n' "$d"
    cat "$REPO/build.sh"
    printf '\n%sA\n' "$d"
    printf 'cat > "$RPW/runner.sh" <<'"'"'%sB'"'"'\n' "$d"
    emit_runner
    printf '\n%sB\n' "$d"
    printf 'ENVF="/dev/shm/rpw/env.%s"\n' "$RPW_RUN_ID"
    printf 'cat > "$ENVF" <<'"'"'%sC'"'"'\n' "$d"
    for k in $FORWARD_KEYS; do
        v="$(var "$k")"
        [ -z "$v" ] || printf 'export %s=%q\n' "$k" "$v"
    done
    printf '%sC\n' "$d"
    printf 'LOG="$RPW/logs/%s.log"\n' "$RPW_RUN_ID"
    printf 'ln -sfn "logs/%s.log" "$RPW/current.log"\n' "$RPW_RUN_ID"
    cat <<'PART2'
: > "$LOG"
rm -f "$RPW/build.pid"
setsid flock -n "$RPW/lock" bash "$RPW/runner.sh" "$ENVF" >"$LOG" 2>&1 </dev/null &
i=0
while [ "$i" -lt 50 ]; do
    [ -s "$RPW/build.pid" ] && break
    sleep 0.1; i=$((i + 1))
done
if [ -s "$RPW/build.pid" ]; then
    echo "__RPW_LAUNCHED__ pgid=$(cat "$RPW/build.pid")"
else
    echo "__RPW_LAUNCH_FAILED__"
    rm -f "$ENVF"
    tail -n 20 "$LOG" 2>/dev/null
    exit 1
fi
PART2
}

start_build() {
    RPW_RUN_ID="$(date -u +%Y%m%d-%H%M%S)-${MODEL}"
    RPW_DRY_RUN=""; [ -z "$DRY_RUN" ] || RPW_DRY_RUN="$DRY_RUN_SECONDS"
    info "Starting build '$MODEL' on $HETZNER_HOST (run $RPW_RUN_ID)..."
    local rc=0
    # process substitution, not a pipeline: remote_capture must run in this shell
    remote_capture < <(generate_start_script) || rc=$?
    case "$REMOTE_OUT" in
        *__RPW_BUSY__*) die "a build is already running on $HETZNER_HOST. Attach: $PROG logs   Cancel: $PROG stop" 3 ;;
        *__RPW_LAUNCHED__*) ;;
        *) printf '%s\n' "$REMOTE_OUT" >&2; die "could not start the build on $HETZNER_HOST (exit $rc)" ;;
    esac
    [ "$rc" -eq 0 ] || die "could not start the build on $HETZNER_HOST (exit $rc)"
    local pg
    pg="$(printf '%s\n' "$REMOTE_OUT" | sed -n 's/^__RPW_LAUNCHED__ //p' | head -n 1)"
    note "started detached ($pg); log on the box: ~/.runpod-workers-remote/logs/$RPW_RUN_ID.log"
}

print_detach_hints() {
    note "reattach: $PROG logs"
    note "status:   $PROG status"
    note "cancel:   $PROG stop"
}

# =============================================================================
# Watch: stream the log; Ctrl-C detaches; reconnect on drops; exit with rc
# =============================================================================
TAG_RE='^[[:space:]]+[A-Za-z0-9._-]+/[A-Za-z0-9._-]+:[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{4}-[0-9a-f]+[[:space:]]*$'

fmt_duration() {
    local s="$1"
    if [ "$s" -ge 3600 ]; then printf '%dh%02dm' $((s / 3600)) $((s % 3600 / 60))
    elif [ "$s" -ge 60 ]; then printf '%dm%02ds' $((s / 60)) $((s % 60))
    else printf '%ds' "$s"; fi
}

STREAM_PID=""; WATCH_TMP=""
WATCH_RC=""; WATCH_TAGS=""; WATCH_START_EPOCH=""; WATCH_LOCAL=""

watch_cleanup() {
    [ -z "$STREAM_PID" ] || kill "$STREAM_PID" 2>/dev/null || true
    [ -z "$WATCH_TMP" ] || rm -f "$WATCH_TMP"
}

on_detach() {
    trap - INT
    watch_cleanup
    printf '\n%s[detached]%s the build keeps running on %s.\n' "$C_Y" "$C_0" "$HETZNER_HOST" >&2
    print_detach_hints
    exit 130
}

remote_tail_script() {   # $1 = first line number to send (1 = whole log)
    cat <<EOF
RPW="\$HOME/.runpod-workers-remote"
[ -e "\$RPW/current.log" ] || { echo __RPW_NOLOG__; exit 0; }
f="\$(readlink -f "\$RPW/current.log")"
pid="\$(cat "\$RPW/build.pid" 2>/dev/null || true)"
if [ -n "\$pid" ] && kill -0 -- "-\$pid" 2>/dev/null; then
    exec tail -n +$1 -f --pid="\$pid" "\$f" 2>/dev/null
else
    exec tail -n +$1 "\$f"
fi
EOF
}

remote_state() {   # prints running | idle | unreachable (never fatal)
    local out
    out="$(rssh bash -s 2>/dev/null <<'EOF'
RPW="$HOME/.runpod-workers-remote"; mkdir -p "$RPW"
if flock -n "$RPW/lock" true 2>/dev/null; then echo idle; else echo running; fi
EOF
)" || out=""
    echo "${out:-unreachable}"
}

remote_line_count() {   # lines in the log on the box right now (0 if unreachable)
    local n
    n="$(rssh bash -s 2>/dev/null <<'EOF'
wc -l < "$HOME/.runpod-workers-remote/current.log" 2>/dev/null | tr -d ' '
EOF
)" || n=0
    echo "${n:-0}"
}

# One log line: exit sentinel, start marker, pushed-tag lines; everything else
# is echoed verbatim. Updates WATCH_RC / WATCH_TAGS / WATCH_START_EPOCH.
watch_line() {
    local line="$1" t
    case "$line" in
        __RPW_EXIT__=*) WATCH_RC="${line#__RPW_EXIT__=}"
            [ -z "$WATCH_LOCAL" ] || printf '%s\n' "$line" >> "$WATCH_LOCAL" ;;
        __RPW_NOLOG__)  trap - INT; watch_cleanup; die "no build has ever been run from this tool on $HETZNER_HOST" ;;
        __RPW_START__*)
            WATCH_START_EPOCH="${line##*epoch=}"; WATCH_START_EPOCH="${WATCH_START_EPOCH%% *}"
            if [ -n "$ONDEMAND" ]; then
                WATCH_LOCAL="${line#*run=}"; WATCH_LOCAL="$LOCAL_LOGS/${WATCH_LOCAL%% *}.log"
                mkdir -p "$LOCAL_LOGS"; : > "$WATCH_LOCAL"; ln -sfn "$WATCH_LOCAL" "$LOCAL_LOGS/last.log"
            fi
            printf '%s[remote]%s %s\n' "$C_B" "$C_0" "${line#__RPW_START__ }" ;;
        *)
            printf '%s\n' "$line"
            [ -z "$WATCH_LOCAL" ] || printf '%s\n' "$line" >> "$WATCH_LOCAL"
            if [[ "$line" =~ $TAG_RE ]]; then
                t="${line//[[:space:]]/}"
                case " $WATCH_TAGS " in *" $t "*) ;; *) WATCH_TAGS="$WATCH_TAGS $t" ;; esac
            fi ;;
    esac
}

# Stream the log until the exit sentinel arrives. The remote tail runs in the
# background into a local buffer file that is drained once a second (only
# complete lines), so three failure modes are all handled from the last line
# seen: the ssh connection drops (reconnect with backoff), the build dies
# without a sentinel (reported), and the remote tail goes quiet although the
# log keeps growing — seen with some tail implementations — (stream restarted).
run_watch() {
    local count=0 attempts=0 final_replay=0 stalled=0 state got seen total idle line delay t
    WATCH_RC=""; WATCH_TAGS=""; WATCH_START_EPOCH=""
    WATCH_TMP="$(mktemp)"
    info "Streaming the build log from $HETZNER_HOST (Ctrl-C detaches; the build keeps running)"
    trap on_detach INT
    while :; do
        : > "$WATCH_TMP"
        rssh bash -s <<<"$(remote_tail_script "$((count + 1))")" > "$WATCH_TMP" 2>/dev/null &
        STREAM_PID=$!
        seen=0; idle=0; got=0; stalled=0
        while :; do
            total="$(wc -l < "$WATCH_TMP" | tr -d ' ')"
            if [ "$total" -gt "$seen" ]; then
                while IFS= read -r line; do watch_line "$line"; done \
                    < <(tail -n "+$((seen + 1))" "$WATCH_TMP" | head -n "$((total - seen))")
                count=$((count + total - seen)); seen=$total; got=1; idle=0
                [ -z "$WATCH_RC" ] || break
            fi
            kill -0 "$STREAM_PID" 2>/dev/null || break          # stream ended (EOF)
            sleep 1; idle=$((idle + 1))
            if [ "$idle" -ge 90 ]; then                          # quiet for 90 s: stalled?
                idle=0
                if [ "$(remote_line_count)" -gt "$count" ]; then
                    warn "the log stream from $HETZNER_HOST went quiet although the log grew; restarting it from line $((count + 1))"
                    stalled=1
                    break
                fi
            fi
        done
        kill "$STREAM_PID" 2>/dev/null || true
        wait "$STREAM_PID" 2>/dev/null || true
        STREAM_PID=""
        [ -z "$WATCH_RC" ] || break
        [ "$stalled" = 0 ] || continue
        # Stream ended without the exit sentinel: connection drop, or the build died.
        state="$(remote_state)"
        case "$state" in
            idle)
                if [ "$final_replay" = 1 ]; then
                    trap - INT; watch_cleanup
                    die "the build on $HETZNER_HOST ended without an exit marker (OOM kill? reboot?). Inspect with: $PROG status"
                fi
                final_replay=1 ;;
            *)
                [ "$got" = 0 ] || attempts=0
                attempts=$((attempts + 1))
                if [ "$attempts" -gt 40 ]; then
                    trap - INT; watch_cleanup
                    warn "lost the connection to $HETZNER_HOST; the build is still running there."
                    print_detach_hints
                    exit 130
                fi
                delay=$(( attempts < 5 ? attempts * 3 : 15 ))
                warn "connection to $HETZNER_HOST dropped ($state); reconnecting in ${delay}s (attempt $attempts)..."
                sleep "$delay" ;;
        esac
    done
    trap - INT
    rm -f "$WATCH_TMP"; WATCH_TMP=""
    local elapsed=""
    [ -z "$WATCH_START_EPOCH" ] || elapsed=" in $(fmt_duration $(( $(date +%s) - WATCH_START_EPOCH )))"
    echo "============================================="
    if [ "$WATCH_RC" = 0 ]; then
        printf ' %s✓ Build finished%s (exit 0)%s\n' "$C_G" "$C_0" "$elapsed"
    else
        printf ' %s✗ Build FAILED%s (exit %s)%s\n' "$C_R" "$C_0" "$WATCH_RC" "$elapsed"
    fi
    for t in $WATCH_TAGS; do echo "     image: $t"; done
    [ -z "$WATCH_LOCAL" ] || echo "     log:   $WATCH_LOCAL"
    echo "============================================="
    [ -z "$ONDEMAND" ] || note "$OD_NAME deletes itself when unused at minute 50 of its hour; a build started before then reuses it."
    return "$WATCH_RC"
}

# =============================================================================
# status / stop / ssh / setup
# =============================================================================
cmd_status() {
    remote_capture <<'EOF' || die "could not query $HETZNER_HOST"
RPW="$HOME/.runpod-workers-remote"; mkdir -p "$RPW"
[ ! -f "$RPW/build.meta" ] || sed 's/^/meta_/' "$RPW/build.meta"
if flock -n "$RPW/lock" true 2>/dev/null; then echo state=idle; else echo state=running; fi
echo "log=$(readlink "$RPW/current.log" 2>/dev/null || true)"
echo "lines=$(wc -l < "$RPW/current.log" 2>/dev/null | tr -d ' ' || true)"
echo "exit=$(grep -m1 '^__RPW_EXIT__=' "$RPW/current.log" 2>/dev/null | cut -d= -f2 || true)"
echo "disk=$( { df -h /var/lib/docker 2>/dev/null || df -h /; } | awk 'NR==2{print $4" free of "$2" ("$5" used) on "$6}')"
echo "__TAIL__"
tail -n 8 "$RPW/current.log" 2>/dev/null || true
EOF
    local out="$REMOTE_OUT" state started elapsed=""
    state="$(field "$out" state)"
    started="$(field "$out" meta_started)"
    [ -z "$started" ] || elapsed="$(fmt_duration $(( $(date +%s) - started )))"
    printf '%sBuild box%s %s@%s\n' "$C_B" "$C_0" "$HETZNER_USER" "$HETZNER_HOST"
    [ -z "$ONDEMAND" ] || printf '  server:   %s\n' "$(od_describe)"
    if [ "$state" = running ]; then
        printf '  state:    %sRUNNING%s for %s (pgid %s)\n' "$C_G" "$C_0" "$elapsed" "$(field "$out" meta_pgid)"
    elif [ -n "$(field "$out" meta_run_id)" ]; then
        printf '  state:    idle (last build exited %s, started %s ago)\n' "$(field "$out" exit)" "$elapsed"
    else
        printf '  state:    idle (no build has been run from this tool yet)\n'
    fi
    [ -z "$(field "$out" meta_run_id)" ] || {
        printf '  target:   %s   branch: %s\n' "$(field "$out" meta_model)" "$(field "$out" meta_branch)"
        printf '  run:      %s   (%s log lines)\n' "$(field "$out" meta_run_id)" "$(field "$out" lines)"
    }
    printf '  disk:     %s\n' "$(field "$out" disk)"
    if printf '%s\n' "$out" | grep -q '^__TAIL__$'; then
        printf '  %s--- last log lines ---%s\n' "$C_B" "$C_0"
        printf '%s\n' "$out" | sed -n '/^__TAIL__$/,$p' | sed '1d; s/^/  | /'
    fi
}

cmd_stop() {
    info "Stopping the build on $HETZNER_HOST..."
    local force="${FORCE:-0}"
    remote_capture <<EOF || true
RPW="\$HOME/.runpod-workers-remote"
pid="\$(cat "\$RPW/build.pid" 2>/dev/null || true)"
if [ -z "\$pid" ] || ! kill -0 -- "-\$pid" 2>/dev/null; then echo __RPW_NOTRUNNING__; exit 0; fi
kill -TERM -- "-\$pid" 2>/dev/null || true
i=0
while [ "\$i" -lt 30 ] && kill -0 -- "-\$pid" 2>/dev/null; do sleep 1; i=\$((i + 1)); done
if kill -0 -- "-\$pid" 2>/dev/null; then
    if [ "$force" = 1 ]; then kill -KILL -- "-\$pid" 2>/dev/null || true; sleep 1
    else echo __RPW_STILLRUNNING__; exit 0; fi
fi
echo "[stopped by $PROG at \$(date -u +%Y-%m-%dT%H:%M:%SZ)]" >> "\$RPW/current.log"
echo "__RPW_EXIT__=143" >> "\$RPW/current.log"
rm -f "\$RPW/build.pid"
echo __RPW_STOPPED__
EOF
    case "$REMOTE_OUT" in
        *__RPW_NOTRUNNING__*)   note "nothing is running." ;;
        *__RPW_STILLRUNNING__*) die "the build ignored SIGTERM for 30 s. Rerun with: $PROG stop --force" ;;
        *__RPW_STOPPED__*)      note "stopped. Docker Hub drops any half-pushed layers on its own." ;;
        *) die "unexpected reply from $HETZNER_HOST: $REMOTE_OUT" ;;
    esac
}

cmd_setup() {
    local pub="${ARGS[0]:-$HOME/.ssh/id_ed25519.pub}"
    pub="${pub/#\~/$HOME}"
    [ -f "$pub" ] || die "public key not found: $pub  (generate one with: ssh-keygen -t ed25519)" 2
    info "Installing $pub into $HETZNER_USER@$HETZNER_HOST:~/.ssh/authorized_keys"
    rssh 'umask 077; mkdir -p ~/.ssh; k="$(cat)"; touch ~/.ssh/authorized_keys;
          grep -qxF "$k" ~/.ssh/authorized_keys || printf "%s\n" "$k" >> ~/.ssh/authorized_keys; echo ok' < "$pub" \
        | grep -q '^ok$' || die "could not install the key on $HETZNER_HOST"
    note "done. To stop using the password, set in $ENV_FILE:  HETZNER_SSH_KEY=${pub%.pub}"
}

# =============================================================================
# Build orchestration
# =============================================================================
yn() { if [ -n "$1" ]; then echo set; else echo "${C_Y}MISSING${C_0}"; fi; }

print_summary() {
    local push="yes" mode="real build" w
    [ -z "$NO_PUSH" ] || push="no (NO_PUSH=1, build only)"
    [ -z "$DRY_RUN" ] || mode="${C_Y}DRY RUN${C_0} (${DRY_RUN_SECONDS}s of fake work, nothing is built)"
    printf '\n%sRemote build%s\n' "$C_B" "$C_0" >&2
    if [ -z "$ONDEMAND" ]; then
        note "host:       $HETZNER_USER@$HETZNER_HOST:$HETZNER_PORT  [$AUTH_MODE]"
    elif [ -n "$OD_ID" ]; then
        note "server:     reusing $(od_describe)"
    else
        note "server:     a new $HCLOUD_SERVER_TYPE is created for this build and deletes itself afterwards"
    fi
    note "target:     $MODEL"
    note "branch:     $BRANCH"
    note "namespace:  ${IMAGE_NAMESPACE:-jmendapara}"
    [ -z "${ENV_FILE_FALLBACK:-}" ] || note "settings:   $ENV_FILE (this worktree has no .env; pass --env-file for another account)"
    [ "$MODEL" = base ] || note "base tag:   ${BASE_TAG:-auto-discover newest on Docker Hub}"
    [ "$MODEL" != base ] && [ "$MODEL" != all ] || note "comfyui:    ${COMFYUI_VERSION:-latest}"
    note "push:       $push"
    note "secrets:    dockerhub=$(yn "$DOCKERHUB_TOKEN")  huggingface=$(yn "$HUGGINGFACE_ACCESS_TOKEN")  civitai=$(yn "$CIVITAI_TOKEN")"
    note "mode:       $mode"
    for w in ${BRANCH_WARNINGS[@]+"${BRANCH_WARNINGS[@]}"}; do warn "$w"; done
    echo >&2
}

confirm() {
    [ -z "$YES" ] || return 0
    [ -t 0 ] || die "stdin is not a terminal; pass -y to skip the confirmation" 2
    local a
    read -r -p "Proceed? [Y/n] " a || a=n
    case "$a" in ''|y|Y|yes|YES) ;; *) die "aborted" 130 ;; esac
}

cmd_build() {
    MODEL="${ARGS[0]:-}"
    [ -n "$MODEL" ] || choose_target
    is_target "$MODEL" || die "unknown target '$MODEL'. See: $PROG models" 2
    if [ -z "$DRY_RUN" ] && { [ -z "$DOCKERHUB_USERNAME" ] || [ -z "$DOCKERHUB_TOKEN" ]; }; then
        die "DOCKERHUB_USERNAME and DOCKERHUB_TOKEN must be set in $ENV_FILE (build.sh logs into Docker Hub with them)" 2
    fi
    resolve_branch
    check_branch
    # On demand, a server that is still up is reused; a new one is only created
    # after the confirmation below.
    if [ -z "$ONDEMAND" ]; then run_preflight
    elif od_find; then od_ready quiet; run_preflight; fi
    print_summary
    if [ "$PRE_STATE" = busy ]; then
        warn "a build is already running on $HETZNER_HOST — only one at a time."
        if [ -n "$YES" ] || [ ! -t 0 ]; then
            die "not starting a second build. Attach: $PROG logs   Cancel: $PROG stop" 3
        fi
        local a
        read -r -p "Attach to the running build instead? [Y/n] " a || a=n
        case "$a" in
            ''|y|Y|yes|YES) run_watch || exit $?; exit 0 ;;
            *) die "aborted. Cancel the running build with: $PROG stop" 3 ;;
        esac
    fi
    confirm
    if [ -n "$ONDEMAND" ] && [ -z "$OD_ID" ]; then od_create; run_preflight; fi
    start_build
    if [ -n "$NO_WATCH" ] || [ "$COMMAND" = start ]; then
        print_detach_hints
        exit 0
    fi
    run_watch || exit $?
}

# =============================================================================
# Main
# =============================================================================
# RPW_LIBRARY_MODE=1 lets a test harness `source` this file for its functions.
if [ -n "${RPW_LIBRARY_MODE:-}" ]; then return 0 2>/dev/null || exit 0; fi

ENV_FILE="${RPW_ENV_FILE:-$REPO/.env}"
ENV_FILE_GIVEN="${RPW_ENV_FILE:+1}"
CLI_HOST=""; CLI_PORT=""; CLI_USER=""; CLI_BRANCH=""; CLI_NO_PUSH=""
CLI_BASE_TAG=""; CLI_NAMESPACE=""; CLI_COMFYUI=""
DRY_RUN=""; DRY_RUN_SECONDS=10; NO_WATCH=""; FORCE=""; RESET_HOSTKEY=""; YES=""
POSITIONAL=()

need_arg() { [ $# -ge 2 ] && [ -n "$2" ] || die "option $1 needs a value" 2; }

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help)          usage; exit 0 ;;
        --env-file)         need_arg "$@"; ENV_FILE="$2"; ENV_FILE_GIVEN=1; shift 2 ;;
        --host)             need_arg "$@"; CLI_HOST="$2"; shift 2 ;;
        --port)             need_arg "$@"; CLI_PORT="$2"; shift 2 ;;
        --user)             need_arg "$@"; CLI_USER="$2"; shift 2 ;;
        --branch)           need_arg "$@"; CLI_BRANCH="$2"; shift 2 ;;
        --no-push)          CLI_NO_PUSH=1; shift ;;
        --base-tag)         need_arg "$@"; CLI_BASE_TAG="$2"; shift 2 ;;
        --namespace)        need_arg "$@"; CLI_NAMESPACE="$2"; shift 2 ;;
        --comfyui-version)  need_arg "$@"; CLI_COMFYUI="$2"; shift 2 ;;
        --dry-run)          DRY_RUN=1; shift ;;
        --dry-run-seconds)  need_arg "$@"; DRY_RUN=1; DRY_RUN_SECONDS="$2"; shift 2 ;;
        --no-watch)         NO_WATCH=1; shift ;;
        --force)            FORCE=1; shift ;;
        --reset-hostkey)    RESET_HOSTKEY=1; shift ;;
        -y|--yes)           YES=1; shift ;;
        --)                 shift; while [ $# -gt 0 ]; do POSITIONAL+=("$1"); shift; done ;;
        -*)                 die "unknown option: $1 (see --help)" 2 ;;
        *)
            POSITIONAL+=("$1"); shift
            if [ "${POSITIONAL[0]}" = ssh ]; then   # everything after 'ssh' is the remote command
                while [ $# -gt 0 ]; do POSITIONAL+=("$1"); shift; done
            fi ;;
    esac
done

COMMAND="${POSITIONAL[0]:-build}"
ARGS=()
i=1
while [ "$i" -lt "${#POSITIONAL[@]}" ]; do ARGS+=("${POSITIONAL[$i]}"); i=$((i + 1)); done

case "$COMMAND" in
    build|start|logs|attach|status|stop|preflight|models|ssh|setup|hold|destroy) ;;
    *)
        if is_target "$COMMAND"; then
            ARGS=("$COMMAND" ${ARGS[@]+"${ARGS[@]}"}); COMMAND=build
        else
            die "unknown command or target '$COMMAND' (see --help, or: $PROG models)" 2
        fi ;;
esac

if [ "$COMMAND" = models ]; then list_targets; exit 0; fi

# A git worktree without its own .env uses the main checkout's, so the secrets
# live in one file however many worktrees exist.
if [ ! -f "$ENV_FILE" ] && [ -z "$ENV_FILE_GIVEN" ]; then
    MAIN_CHECKOUT="$(git -C "$REPO" worktree list --porcelain 2>/dev/null | sed -n '1s/^worktree //p')"
    if [ -n "$MAIN_CHECKOUT" ] && [ -f "$MAIN_CHECKOUT/.env" ]; then ENV_FILE="$MAIN_CHECKOUT/.env"; ENV_FILE_FALLBACK=1; fi
fi
load_env_file "$ENV_FILE"
[ -z "$CLI_HOST" ]      || HETZNER_HOST="$CLI_HOST"
[ -z "$CLI_PORT" ]      || HETZNER_PORT="$CLI_PORT"
[ -z "$CLI_USER" ]      || HETZNER_USER="$CLI_USER"
[ -z "$CLI_BRANCH" ]    || BRANCH="$CLI_BRANCH"
[ -z "$CLI_NO_PUSH" ]   || NO_PUSH=1
[ -z "$CLI_BASE_TAG" ]  || BASE_TAG="$CLI_BASE_TAG"
[ -z "$CLI_NAMESPACE" ] || IMAGE_NAMESPACE="$CLI_NAMESPACE"
[ -z "$CLI_COMFYUI" ]   || COMFYUI_VERSION="$CLI_COMFYUI"
HETZNER_PORT="${HETZNER_PORT:-22}"
HETZNER_USER="${HETZNER_USER:-root}"

HCLOUD_SERVER_TYPE="${HCLOUD_SERVER_TYPE:-cpx52}"
HCLOUD_LOCATION="${HCLOUD_LOCATION:-hel1,fsn1,nbg1}"
HCLOUD_IMAGE="${HCLOUD_IMAGE:-ubuntu-24.04}"
HCLOUD_MAX_HOURS="${HCLOUD_MAX_HOURS:-24}"
case "$HCLOUD_MAX_HOURS" in ''|*[!0-9]*) die "HCLOUD_MAX_HOURS must be a whole number of hours" 2 ;; esac

if [ ! -f "$ENV_FILE" ] && [ -z "$HETZNER_HOST" ] && [ -z "$HCLOUD_TOKEN" ]; then
    die "no $ENV_FILE found. Create it with:  cp .env.example .env && chmod 600 .env  (then fill it in)" 2
fi

# HCLOUD_TOKEN means on demand, unless --host names a fixed box for this run.
if [ -n "$HCLOUD_TOKEN" ] && [ -z "$CLI_HOST" ]; then ONDEMAND=1; fi

if [ -z "$ONDEMAND" ]; then
    case "$COMMAND" in hold|destroy) die "'$COMMAND' is for the on-demand server (set HCLOUD_TOKEN in $ENV_FILE)" 2 ;; esac
    setup_ssh
    [ -z "$RESET_HOSTKEY" ] || reset_hostkey
else
    case "$COMMAND" in
        build|start) ;;                                   # cmd_build finds or creates the server
        destroy)     cmd_destroy; exit 0 ;;
        setup)       die "not needed on demand: build servers are created with the key $OD_KEY and no password" 2 ;;
        # A shell is a reason to have a server. Getting it ready must not read our stdin:
        # callers pipe data into the command (tar ... | remote-build.sh ssh 'tar -x ...').
        ssh)         if od_find </dev/null; then od_ready quiet </dev/null; else od_create </dev/null; fi ;;
        *)
            if ! od_find; then
                if [ "$COMMAND" = logs ] || [ "$COMMAND" = attach ]; then
                    [ -f "$LOCAL_LOGS/last.log" ] || die "no build server exists, and no build log was saved on this machine"
                    note "the build server is gone; this is the copy saved here while the build was watched:"
                    cat "$LOCAL_LOGS/last.log"
                else
                    note "no build server exists: nothing is running and nothing is being billed."
                    note "'$PROG <target>' creates one ($HCLOUD_SERVER_TYPE) and it deletes itself afterwards."
                fi
                exit 0
            fi ;;
    esac
fi

case "$COMMAND" in
    build|start)  cmd_build ;;
    logs|attach)  run_watch || exit $? ;;
    status)       cmd_status ;;
    stop)         cmd_stop ;;
    preflight)    run_preflight ;;
    setup)        cmd_setup ;;
    hold)         cmd_hold ;;
    ssh)
        if [ "${#ARGS[@]}" -eq 0 ]; then rssh -t; else rssh -t "${ARGS[@]}"; fi ;;
esac
