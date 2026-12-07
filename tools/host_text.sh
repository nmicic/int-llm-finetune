# Sourced, never run: the rules that replace the hosts' details in text, shared by the host tools.
#   . "$here/tools/host_text.sh"
# It only defines the variable and functions below: it sets no shell option, reads no config and changes nothing.
#
# HT_CPU     perl program (for perl -p or -pi) that replaces the second machine's details, read from the
#            environment variables that cpu_vars sets: $CPU_WORK/repo/ is dropped (paths become repo-relative), any
#            path up to site-packages/ or dist-packages/ becomes <site>/, any other path up to torch/,
#            transformers/, safetensors/, tokenizers/ or numpy/ <site>/torch/ etc. (torch's build paths
#            /.../torch/csrc/ are kept), any other path up to lib/pythonN.M/ <python>/lib/pythonN.M/, $CPU_LOCK
#            <CPU_LOCK>, the folder of $CPU_PY (when it is absolute) <CPU_PY>, $CPU_WORK <CPU_WORK>, $CPU_HOST
#            (user@host) and its host part (not inside a longer name) <CPU_HOST>, and /home/USER, /Users/USER and
#            /root <home>, quoted or not (/dev/root is kept). An empty value gives no rule. Used by
#            tools/second_machine.sh (step 5) and tools/sync.sh scrub.
# cpu_vars   sets and exports HT_CPU's values (S_CWORK, S_CLOCK, S_CPY, S_CUHOST, S_CHOST) from CPU_WORK,
#            CPU_LOCK, CPU_PY and CPU_HOST (config.cpu.local.sh, sourced by the caller); an unset one gives none.
# host_msgs FILE USER@HOST WORK WORKTEXT [LOCK]
#            prints FILE (messages of ssh, rsync or tar on the workstation) on stdout with WORK replaced by WORKTEXT,
#            LOCK by <lock>, USER@HOST and its host part (not inside a longer name) by <host>, "port N" by
#            "port <port>" and "]:N" by "]:<port>" (any number: ssh names the port it used, as in
#            "[host]:2200"), a dotted IPv4 address by <address> (ssh names the address it resolved), and
#            /home/USER and /Users/USER by <home>. Used by tools/sync.sh (show_err) and tools/host_status.sh.
#            Exit status: perl's.

HT_CPU='
  s#\Q$ENV{S_CWORK}\E/repo/##g if length $ENV{S_CWORK};
  s#/[^\s"\x27:\\]*/(?:site|dist)-packages/#<site>/#g;
  s#/[^\s"\x27:\\]*/(torch|transformers|safetensors|tokenizers|numpy)/(?!csrc/)#<site>/$1/#g;
  s#/[^\s"\x27:\\]*/(lib(?:64)?/python\d+(?:\.\d+)?/)#<python>/$1#g;
  s#\Q$ENV{S_CLOCK}\E#<CPU_LOCK>#g if length $ENV{S_CLOCK};
  s#\Q$ENV{S_CPY}\E#<CPU_PY>#g if length $ENV{S_CPY};
  s#\Q$ENV{S_CWORK}\E#<CPU_WORK>#g if length $ENV{S_CWORK};
  s#\Q$ENV{S_CUHOST}\E#<CPU_HOST>#g if length $ENV{S_CUHOST};
  s#(?<![\w.-])\Q$ENV{S_CHOST}\E(?![\w-])#<CPU_HOST>#g if length $ENV{S_CHOST};
  s#/(?:home|Users)/[^/\s"\x27:\\]+#<home>#g; s#(?<![\w.-])/root(?![\w.-])#<home>#g;
'

cpu_vars() {
  S_CWORK=${CPU_WORK:-} S_CLOCK=${CPU_LOCK:-} S_CHOST=${CPU_HOST:-} S_CUHOST=
  S_CPY=$(dirname "${CPU_PY:-.}")
  case "$S_CPY" in /?*) ;; *) S_CPY= ;; esac
  case "$S_CHOST" in *@*) S_CUHOST=$S_CHOST; S_CHOST=${S_CHOST#*@} ;; esac
  export S_CWORK S_CLOCK S_CPY S_CUHOST S_CHOST
}

host_msgs() {
  S_UHOST=$2 S_HOST=${2#*@} S_WORK=$3 S_WTEXT=$4 S_LOCK=${5:-} perl -pe '
    s#\Q$ENV{S_WORK}\E#$ENV{S_WTEXT}#g if length $ENV{S_WORK};
    s#\Q$ENV{S_LOCK}\E#<lock>#g if length $ENV{S_LOCK};
    s#\Q$ENV{S_UHOST}\E#<host>#g if length $ENV{S_UHOST};
    s#(?<![\w.-])\Q$ENV{S_HOST}\E(?![\w-])#<host>#g if length $ENV{S_HOST};
    s#\bport \d+#port <port>#g; s#\]:\d+#]:<port>#g;
    s#(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?!\.?\w)#<address>#g;
    s#/(?:home|Users)/[^/\s"\x27:\\]+#<home>#g' "$1"
}
