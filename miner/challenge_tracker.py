#!/usr/bin/env python3
"""
Challenge Tracker Bot for Score Vision Miner
Tracks all processed challenges and saves them to a single text file
"""

import json
import os
import time
from datetime import datetime
from typing import Dict, List, Any
from loguru import logger

class ChallengeTracker:
    def __init__(self, log_file: str = "/root/score-vision/miner/challenges_log.txt"):
        self.log_file = log_file
        self.ensure_log_file_exists()
        
    def ensure_log_file_exists(self):
        """Create the log file if it doesn't exist"""
        if not os.path.exists(self.log_file):
            with open(self.log_file, 'w') as f:
                f.write("=" * 80 + "\n")
                f.write("SCORE VISION MINER - CHALLENGE TRACKER\n")
                f.write("=" * 80 + "\n")
                f.write(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 80 + "\n\n")
            logger.info(f"Created challenge tracker log file: {self.log_file}")
    
    def log_challenge(self, challenge_data: Dict[str, Any], miner_uid: int = 219):
        """Log a processed challenge to the file"""
        try:
            # Extract key information
            challenge_id = challenge_data.get('challenge_id', 'Unknown')
            game_id = challenge_data.get('game_id', 'Unknown')
            home_team = challenge_data.get('home_team', 'Unknown')
            away_team = challenge_data.get('away_team', 'Unknown')
            total_miners = challenge_data.get('total_miners', 0)
            
            # Find our miner's entry
            our_entry = None
            our_rank = 0
            if 'entries' in challenge_data:
                for i, entry in enumerate(challenge_data['entries']):
                    if entry.get('miner_id') == miner_uid:
                        our_entry = entry
                        our_rank = i + 1
                        break
            
            # Prepare log entry
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            log_entry = f"""
[{timestamp}] CHALLENGE #{challenge_id}
Game: {home_team} vs {away_team}
Total Miners: {total_miners}
"""
            
            if our_entry:
                eval_score = our_entry.get('eval_score', 0)
                speed_score = our_entry.get('speed_score', 0)
                processing_time = our_entry.get('processing_time', 0)
                total_score = our_entry.get('total_score', 0)
                submitted_at = our_entry.get('submitted_at', 'Unknown')
                
                log_entry += f"""Our Results (UID {miner_uid}):
  Rank: #{our_rank}/{total_miners}
  Eval Score: {eval_score:.4f}
  Speed Score: {speed_score:.4f}
  Processing Time: {processing_time:.2f}s
  Total Score: {total_score:.4f}
  Submitted: {submitted_at}
"""
                
                # Performance analysis
                if speed_score == 0.0:
                    log_entry += "  ❌ TIMEOUT DETECTED - Speed score is 0.0 (CRITICAL ISSUE)\n"
                elif speed_score < 0.3:
                    log_entry += "  ⚠️  VERY SLOW - Speed score below 0.3\n"
                elif speed_score < 0.7:
                    log_entry += "  ⚠️  SLOW PROCESSING - Speed score below 0.7\n"
                elif speed_score < 0.9:
                    log_entry += "  ✅ GOOD SPEED - Speed score above 0.7\n"
                else:
                    log_entry += "  🏆 EXCELLENT SPEED - Speed score above 0.9\n"
                
                if eval_score < 0.3:
                    log_entry += "  ❌ VERY LOW EVAL SCORE - Below 0.3 (CRITICAL ISSUE)\n"
                elif eval_score < 0.6:
                    log_entry += "  ⚠️  LOW EVAL SCORE - Below 0.6\n"
                elif eval_score < 0.8:
                    log_entry += "  📊 MEDIUM EVAL SCORE - Between 0.6-0.8\n"
                elif eval_score < 0.9:
                    log_entry += "  ✅ HIGH EVAL SCORE - Above 0.8\n"
                else:
                    log_entry += "  🏆 EXCELLENT EVAL SCORE - Above 0.9\n"
                
                if our_rank <= 10:
                    log_entry += "  🏆 TOP 10 RANK!\n"
                elif our_rank <= 30:
                    log_entry += "  📈 GOOD RANK - Top 30\n"
                else:
                    log_entry += "  📉 NEEDS IMPROVEMENT - Bottom half\n"
            else:
                log_entry += f"  ❌ NO ENTRY FOUND for UID {miner_uid}\n"
            
            # Add top 3 performers for comparison
            if 'entries' in challenge_data and len(challenge_data['entries']) >= 3:
                log_entry += "\nTop 3 Performers:\n"
                for i, entry in enumerate(challenge_data['entries'][:3]):
                    rank = i + 1
                    uid = entry.get('miner_id', 'Unknown')
                    total_score = entry.get('total_score', 0)
                    processing_time = entry.get('processing_time', 0)
                    log_entry += f"  #{rank}: UID {uid} - Score: {total_score:.4f} - Time: {processing_time:.2f}s\n"
            
            log_entry += "\n" + "-" * 80 + "\n"
            
            # Append to log file
            with open(self.log_file, 'a') as f:
                f.write(log_entry)
            
            logger.info(f"Logged challenge {challenge_id} to {self.log_file}")
            
        except Exception as e:
            logger.error(f"Error logging challenge: {e}")
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics from the log file"""
        try:
            if not os.path.exists(self.log_file):
                return {"error": "Log file not found"}
            
            with open(self.log_file, 'r') as f:
                content = f.read()
            
            # Count challenges
            challenge_count = content.count('CHALLENGE #')
            
            # Count timeouts
            timeout_count = content.count('TIMEOUT DETECTED')
            
            # Count top 10 ranks
            top10_count = content.count('TOP 10 RANK!')
            
            return {
                "total_challenges": challenge_count,
                "timeouts": timeout_count,
                "top10_ranks": top10_count,
                "success_rate": (challenge_count - timeout_count) / challenge_count if challenge_count > 0 else 0
            }
            
        except Exception as e:
            logger.error(f"Error getting summary stats: {e}")
            return {"error": str(e)}
    
    def print_summary(self):
        """Print a summary of mining performance"""
        stats = self.get_summary_stats()
        
        if "error" in stats:
            print(f"Error getting stats: {stats['error']}")
            return
        
        print("\n" + "=" * 60)
        print("MINING PERFORMANCE SUMMARY")
        print("=" * 60)
        print(f"Total Challenges Processed: {stats['total_challenges']}")
        print(f"Timeouts: {stats['timeouts']}")
        print(f"Top 10 Ranks: {stats['top10_ranks']}")
        print(f"Success Rate: {stats['success_rate']:.1%}")
        print("=" * 60)

# Global tracker instance
challenge_tracker = ChallengeTracker()

def track_challenge(challenge_data: Dict[str, Any], miner_uid: int = 219):
    """Convenience function to track a challenge"""
    challenge_tracker.log_challenge(challenge_data, miner_uid)

if __name__ == "__main__":
    # Test the tracker
    test_challenge = {
        "challenge_id": 12345,
        "game_id": "2024-01-01_TEAM_A_TEAM_B",
        "home_team": "TEAM A",
        "away_team": "TEAM B",
        "total_miners": 60,
        "entries": [
            {
                "miner_id": 219,
                "eval_score": 0.8,
                "speed_score": 0.9,
                "processing_time": 2.5,
                "total_score": 0.85,
                "submitted_at": "2024-01-01T12:00:00Z"
            }
        ]
    }
    
    tracker = ChallengeTracker()
    tracker.log_challenge(test_challenge, 219)
    tracker.print_summary()
