#!/bin/zsh
# как run.sh, но с референсами: photo.jpg (сходство) и style.png (стиль)
cd "${0:A:h}"
for d in "$@"; do
  ( cd "$d" && codex exec --skip-git-repo-check -s workspace-write -C . -i photo.jpg -i style.png -o last.txt - < prompt.txt > log.txt 2>&1; echo "$d exit=$? $(ls out.png 2>/dev/null)" >> ../done.txt ) &
done
wait
echo ALL_DONE >> done.txt
