# Copyright (c) 2026 Furkan Selim Cetin <mail@furkancetin.dev>
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Developed at the German Cancer Research Center (DKFZ).

# Enable with: source run/completion.bash
# Bash 4.3+; metadata is read once, without executing any project commands.

_live_stack_enable_completion() {
    local root interpreter metadata command spec path
    local -a commands
    root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd) || return
    interpreter=${LIVE_STACK_COMPLETION_PYTHON:-${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}}
    interpreter=${interpreter:-$root/.venv/bin/python}
    if [[ ! -x $interpreter ]]; then
        printf 'Project Python not found: %s. Activate your environment or set LIVE_STACK_COMPLETION_PYTHON to its Python executable.\n' "$interpreter" >&2
        return 1
    fi
    metadata=$("$interpreter" "$root/run/completion_metadata.py") || return
    # The generator quotes every key and value using shlex.quote.
    eval "$metadata"
    declare -gA _live_stack_previous_completion
    commands=(python python3 python3.10 python3.11 .venv/bin/python "$interpreter" bash)
    for path in "${!_live_stack_flags[@]}"; do
        commands+=("$path" "${path#"$root/"}" "./${path#"$root/"}")
    done
    for command in "${commands[@]}"; do
        # Load and retain standard completion (e.g. Python's -m completion).
        spec=$(complete -p "$command" 2>/dev/null) || spec=
        if [[ -z $spec ]] && declare -F _completion_loader >/dev/null; then
            _completion_loader "$command" >/dev/null 2>&1 || true
            spec=$(complete -p "$command" 2>/dev/null) || spec=
        fi
        if [[ $spec =~ -F[[:space:]]+([a-zA-Z_][a-zA-Z_0-9]*) ]] &&
            [[ ${BASH_REMATCH[1]} != _live_stack_complete ]]; then
            _live_stack_previous_completion["$command"]=${BASH_REMATCH[1]}
        fi
        complete -o bashdefault -o default -F _live_stack_complete "$command"
    done
}

_live_stack_complete() {
    local cur=${COMP_WORDS[COMP_CWORD]} prev=${COMP_WORDS[COMP_CWORD-1]}
    local script=${COMP_WORDS[0]} command=${COMP_WORDS[0]} word path values candidate
    local i=1 argument_start=1
    COMPREPLY=()
    case ${command##*/} in
        python*|bash)
            script=
            while (( i < COMP_CWORD )); do
                word=${COMP_WORDS[i]}
                case $word in
                    -m|-c|-m?*|-c?*) break ;;
                    -W|-X) ((i+=2)); continue ;;
                    --) ((i+=1)); script=${COMP_WORDS[i]-}; break ;;
                    -*) ((i+=1)); continue ;;
                    *) script=$word; break ;;
                esac
            done
            argument_start=$((i+1))
            ;;
    esac
    if [[ -n $script && -f $script ]]; then
        path=$(realpath -- "$script")
        if [[ -n ${_live_stack_flags[$path]-} ]]; then
            # After --, argparse treats all remaining words as positional inputs.
            for ((i=argument_start; i<COMP_CWORD; i++)); do
                [[ ${COMP_WORDS[i]} == -- ]] && return 0
            done
            values=${_live_stack_choices["$path|$prev"]-}
            if [[ -n $values ]]; then
                while IFS= read -r candidate; do
                    [[ $candidate == "$cur"* ]] && COMPREPLY+=("$candidate")
                done <<< "$values"
                return 0
            fi
            if [[ $cur == -* ]]; then
                mapfile -t COMPREPLY < <(compgen -W "${_live_stack_flags[$path]}" -- "$cur")
            fi
            return 0
        fi
    fi
    local previous=${_live_stack_previous_completion[$command]-}
    if [[ -n $previous ]] && declare -F "$previous" >/dev/null; then
        "$previous" "$@"
        return $?
    fi
    return 0
}

_live_stack_enable_completion
