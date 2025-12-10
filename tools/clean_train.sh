#!/bin/bash
KEYWORD=${1:-"train"}
ps -ef | grep "$KEYWORD" | grep -v grep | awk '{print $2}' | xargs kill -9
echo "已杀死包含 '$KEYWORD' 的进程"
EOF