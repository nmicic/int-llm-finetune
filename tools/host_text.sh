# Sourced, never run: the rules that replace the hosts' details in text, shared by the host tools.
#   . "$here/tools/host_text.sh"
# It only defines the variables and functions below: it sets no shell option, reads no config and changes nothing.
# A host name matches in any case (ssh prints it in lower case, whatever the config says); a path only in its own.
#
# HT_ADDR    regex of an address (Perl with /x, Python with re.X and re.ASCII: tools/privacy_check.py reads it from
#            this file): an IPv4 dotted quad, or IPv6 (hex groups of 1 to 4 digits: eight of them, or fewer with "::",
#            or ending in an IPv4 quad; an optional %zone), not inside a longer word, number or version. Not taken:
#            times (12:34:56, 01:02:03.456), ratios (1:2:3, 16:9), "::" scopes (torch::autograd, std::vector,
#            c10::Error, at::Tensor), a bare "::", MAC addresses, versions of three or five parts (2.8.0,
#            570.124.06, 1.2.3.4.5, v1.2.3.4). Taken although not addresses: a four-part version (2.21.5.1), a scope
#            of hex letters only (abc::def), an octet above 255 (999.1.1.1), a slice such as x[::2] ("::2").
# HT_MSG     regex (as HT_ADDR) of a message line of ssh, rsync, scp or sftp: one that starts (after blanks; or after
#            \r, \v, \f or \x1c-\x1e, where Python's splitlines starts a line) with "ssh:", "scp:", "sftp:",
#            "rsync:", "rsync error:", "openrsync:", "kex_exchange_identification:", "ssh_exchange_identification:",
#            "client_loop:", "packet_write_wait:" or "debug1:", or that holds "Connection closed by", "Connection
#            reset by", "Connection refused", "Connection timed out", "Connection to ... closed", "connect to host",
#            "Permanently added", "authenticity of host", "Received disconnect from", "Disconnected from", "Could
#            not resolve hostname", "Host key verification failed", "port N" after a host form (a name with a dot or
#            colon, an address, a bracketed one) or "[...]:N". tools/sync.sh scrub replaces the addresses of such
#            lines by <address>; tools/privacy_check.py flags them ("an address in an ssh or rsync message").
# HT_PATHS   perl program that replaces configured paths, the longest value first (a path inside another, such as a
#            checkpoint inside MODELS_DIR or a CPU_WORK that starts with REMOTE_WORK, is replaced as a whole; equal
#            lengths in list order). The list is S_PATHS: words NAME=TEXT, each naming an environment variable whose
#            value becomes TEXT (an empty TEXT drops it); an empty or unset value gives no rule. Used by tools/sync.sh
#            (pull, fetch, and scrub with the words of both configs) and by HT_CPU.
# HT_CPU_PATHS  the words of S_PATHS for the second machine: $CPU_WORK/repo/ dropped (paths become repo-relative),
#            $CPU_LOCK <CPU_LOCK>, the folder of $CPU_PY (when it is absolute) <CPU_PY>, $CPU_WORK <CPU_WORK>.
# HT_CPU_SITE   perl program: $CPU_WORK/repo/ dropped, then any path up to site-packages/ or dist-packages/ <site>/,
#            any other path up to torch/, transformers/, safetensors/, tokenizers/ or numpy/ <site>/torch/ etc.
#            (torch's build paths /.../torch/csrc/ are kept), any other path up to lib/pythonN.M/
#            <python>/lib/pythonN.M/.
# HT_CPU_NAMES  perl program: the folder of a $CPU_PY under the home folder ($HOME/..., ${HOME}/... or ~/...) under
#            any home folder (/home/USER, /Users/USER, /root) or as written ($HOME, ${HOME}, ~) <CPU_PY>; $CPU_HOST
#            (user@host) and its host part (not inside a longer name) <CPU_HOST>; /home/USER, /Users/USER and /root
#            <home>, quoted or not (/dev/root is kept).
# HT_CPU     HT_CPU_SITE, HT_PATHS and HT_CPU_NAMES: the second machine's details, from cpu_vars' values. An empty
#            value gives no rule. Used by tools/second_machine.sh (step 5); tools/sync.sh scrub uses the three parts,
#            with the paths of both configs in one HT_PATHS.
# cpu_vars   sets and exports HT_CPU's values (S_CWORK, S_CWREPO, S_CLOCK, S_CPY, S_CPYH, S_CUHOST, S_CHOST and
#            S_PATHS=$HT_CPU_PATHS) from CPU_WORK, CPU_LOCK, CPU_PY and CPU_HOST (config.cpu.local.sh, sourced by the
#            caller); an unset one gives none.
# host_msgs FILE USER@HOST WORK WORKTEXT [LOCK]
#            prints FILE (messages of ssh, rsync or tar on the workstation) on stdout with WORK replaced by WORKTEXT,
#            LOCK by <lock>, USER@HOST and its host part (not inside a longer name) by <host>, "port N" by
#            "port <port>" and "]:N" by "]:<port>" (any number: ssh names the port it used, as in
#            "[host]:2200"), every address (HT_ADDR, on every line: ssh names the address it resolved) by
#            <address>, and /home/USER and /Users/USER by <home>. Used by tools/sync.sh (show_err) and
#            tools/host_status.sh. Exit status: perl's.

HT_ADDR='
  (?<![0-9A-Za-z_:.])
  (?: (?:[0-9A-Fa-f]{1,4}:){6} (?:[0-9]{1,3}\.){3}[0-9]{1,3}
    | (?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,4})? :: (?:[0-9A-Fa-f]{1,4}:){0,4} (?:[0-9]{1,3}\.){3}[0-9]{1,3}
    | (?:[0-9A-Fa-f]{1,4}:){7} [0-9A-Fa-f]{1,4}
    | [0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,6} :: (?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,6})?
    | :: [0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,6} )
  (?:%[0-9A-Za-z_.-]+)? (?![0-9A-Za-z_:]|\.[0-9A-Za-z_])
  | (?<![0-9A-Za-z_.]) (?:[0-9]{1,3}\.){3}[0-9]{1,3} (?![0-9A-Za-z_]|\.[0-9A-Za-z_])
'
HT_MSG='
  (?:^|[\r\x0b\x0c\x1c-\x1e]) [\ \t]*
    (?:ssh|scp|sftp|rsync|rsync\ error|openrsync|kex_exchange_identification|ssh_exchange_identification
      |client_loop|packet_write_wait|debug1):
  | Connection\ (?:closed\ by|reset\ by|refused|timed\ out) | Connection\ to\ .*\ closed | connect\ to\ host
  | Permanently\ added | authenticity\ of\ host | Received\ disconnect\ from | Disconnected\ from
  | Could\ not\ resolve\ hostname | Host\ key\ verification\ failed
  | [0-9A-Za-z_:-][.:][0-9A-Za-z_.:%-]*\]?\ port\ [0-9] | \[[^\]\s]+\]:[0-9]
'

HT_PATHS='
  BEGIN { my $i = 0;
    for my $w (split " ", $ENV{S_PATHS} // "") {
      my ($n, $t) = split /=/, $w, 2;
      push @HT_P, [$ENV{$n}, $t, $i++] if length($ENV{$n} // "") }
    @HT_P = sort { length $b->[0] <=> length $a->[0] or $a->[2] <=> $b->[2] } @HT_P }
  for my $p (@HT_P) { my ($v, $t) = @$p; s#\Q$v\E#$t#g }
'
HT_CPU_PATHS='S_CWREPO= S_CLOCK=<CPU_LOCK> S_CPY=<CPU_PY> S_CWORK=<CPU_WORK>'
HT_CPU_SITE='
  s#\Q$ENV{S_CWREPO}\E##g if length $ENV{S_CWREPO};
  s#/[^\s"\x27:\\]*/(?:site|dist)-packages/#<site>/#g;
  s#/[^\s"\x27:\\]*/(torch|transformers|safetensors|tokenizers|numpy)/(?!csrc/)#<site>/$1/#g;
  s#/[^\s"\x27:\\]*/(lib(?:64)?/python\d+(?:\.\d+)?/)#<python>/$1#g;
'
HT_CPU_NAMES='
  s#(?:/(?:home|Users)/[^/\s"\x27:\\]+|(?<![\w.-])/root|\$HOME|\$\{HOME\}|(?<![\w.-])~)/\Q$ENV{S_CPYH}\E
    (?![^/\s"\x27:\\])#<CPU_PY>#gx if length $ENV{S_CPYH};
  s#\Q$ENV{S_CUHOST}\E#<CPU_HOST>#gi if length $ENV{S_CUHOST};
  s#(?<![\w.-])\Q$ENV{S_CHOST}\E(?![\w-])#<CPU_HOST>#gi if length $ENV{S_CHOST};
  s#/(?:home|Users)/[^/\s"\x27:\\]+#<home>#g; s#(?<![\w.-])/root(?![\w.-])#<home>#g;
'
HT_CPU="$HT_CPU_SITE $HT_PATHS $HT_CPU_NAMES"

cpu_vars() {
  S_CWORK=${CPU_WORK:-} S_CLOCK=${CPU_LOCK:-} S_CHOST=${CPU_HOST:-} S_CUHOST= S_CPYH=
  S_CWREPO=${CPU_WORK:+$CPU_WORK/repo/}
  S_CPY=$(dirname "${CPU_PY:-.}")
  case "$S_CPY" in
    '$HOME/'?*|'${HOME}/'?*|'~/'?*) S_CPYH=${S_CPY#*/}; S_CPY= ;;   # under the home folder: any home, as written
    /?*) ;;
    *) S_CPY= ;;
  esac
  case "$S_CHOST" in *@*) S_CUHOST=$S_CHOST; S_CHOST=${S_CHOST#*@} ;; esac
  S_PATHS=$HT_CPU_PATHS
  export S_CWORK S_CWREPO S_CLOCK S_CPY S_CPYH S_CUHOST S_CHOST S_PATHS
}

host_msgs() {
  S_UHOST=$2 S_HOST=${2#*@} S_WORK=$3 S_WTEXT=$4 S_LOCK=${5:-} S_ADDR=$HT_ADDR perl -pe '
    BEGIN { $ra = qr/$ENV{S_ADDR}/x }
    s#\Q$ENV{S_WORK}\E#$ENV{S_WTEXT}#g if length $ENV{S_WORK};
    s#\Q$ENV{S_LOCK}\E#<lock>#g if length $ENV{S_LOCK};
    s#\Q$ENV{S_UHOST}\E#<host>#gi if length $ENV{S_UHOST};
    s#(?<![\w.-])\Q$ENV{S_HOST}\E(?![\w-])#<host>#gi if length $ENV{S_HOST};
    s#\bport \d+#port <port>#g; s#\]:\d+#]:<port>#g;
    s#$ra#<address>#g;
    s#/(?:home|Users)/[^/\s"\x27:\\]+#<home>#g' "$1"
}
