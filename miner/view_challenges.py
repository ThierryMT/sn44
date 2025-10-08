#!/usr/bin/env python3
"""
View Challenge Log Script
Shows your mining performance and challenge history
"""

import sys
import os
from challenge_tracker import ChallengeTracker

def main():
    log_file = "/root/score-vision/miner/challenges_log.txt"
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "summary":
            # Show summary only
            tracker = ChallengeTracker(log_file)
            tracker.print_summary()
        elif sys.argv[1] == "tail":
            # Show last N lines
            n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
            if os.path.exists(log_file):
                with open(log_file, 'r') as f:
                    lines = f.readlines()
                    print("".join(lines[-n:]))
            else:
                print("No challenge log found.")
        elif sys.argv[1] == "stats":
            # Show detailed stats
            tracker = ChallengeTracker(log_file)
            stats = tracker.get_summary_stats()
            print("\n" + "=" * 60)
            print("DETAILED MINING STATISTICS")
            print("=" * 60)
            for key, value in stats.items():
                print(f"{key.replace('_', ' ').title()}: {value}")
            print("=" * 60)
        else:
            print("Usage: python view_challenges.py [summary|tail|stats] [lines]")
    else:
        # Show full log
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                print(f.read())
        else:
            print("No challenge log found. Start mining to create the log file.")

if __name__ == "__main__":
    main()
