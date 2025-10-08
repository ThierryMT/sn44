#!/bin/bash
# Quick command to view your mining challenges

cd /root/score-vision
source .venv/bin/activate

case "$1" in
    "summary")
        python miner/view_challenges.py summary
        ;;
    "tail")
        python miner/view_challenges.py tail ${2:-20}
        ;;
    "stats")
        python miner/view_challenges.py stats
        ;;
    "full")
        python miner/view_challenges.py
        ;;
    *)
        echo "Usage: ./my_challenges.sh [summary|tail|stats|full] [lines]"
        echo ""
        echo "Commands:"
        echo "  summary  - Show performance summary"
        echo "  tail N   - Show last N lines (default: 20)"
        echo "  stats    - Show detailed statistics"
        echo "  full     - Show complete log"
        echo ""
        echo "Examples:"
        echo "  ./my_challenges.sh summary"
        echo "  ./my_challenges.sh tail 50"
        echo "  ./my_challenges.sh stats"
        ;;
esac
