#!/bin/zsh
# волна листов Codex, до 8 одновременно; в папке листа: prompt.txt, необязательные photo.jpg и style.png
cd "${0:A:h}"
one() {
  local d=$1; local args=()
  [ -f "$d/photo.jpg" ] && args+=(-i photo.jpg)
  [ -f "$d/style.png" ] && args+=(-i style.png)
  ( cd "$d" && codex exec --skip-git-repo-check -s workspace-write -C . "${args[@]}" -o last.txt - < prompt.txt > log.txt 2>&1; echo "$d exit=$? $(ls out.png 2>/dev/null)" >> ../done.txt )
}
typeset -fx one 2>/dev/null
max=8; running=0
for d in "$@"; do
  one "$d" &
  running=$((running+1))
  if [ $running -ge $max ]; then wait -n 2>/dev/null || wait; running=$((running-1)); fi
done
wait
echo ALL_DONE >> done.txt
