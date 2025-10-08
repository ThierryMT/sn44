#!/usr/bin/env python3
"""
Script to check miner performance using Score Vision API
"""
import asyncio
import httpx
import json
from datetime import datetime

MINER_HOTKEY = "5CB8yyaVjt35DwFHPFxgwZLMbmYkDUJwdH56zLGSh4mGsn44"

async def check_recent_challenges():
    """Check recent completed challenges"""
    print("🔍 Checking recent completed challenges...")
    
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            response = await client.get(
                "https://api.scorevision.io/api/challenges/completed",
                params={"limit": 10}
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"📊 Total completed challenges: {data['total_completed']}")
                print("\n📋 Recent challenges:")
                
                for challenge in data['challenges'][:5]:
                    print(f"   Challenge {challenge['challenge_id']}: {challenge['home_team']} vs {challenge['away_team']} (Chunk {challenge['chunk_id']})")
                    print(f"   Completed: {challenge['completed_at']} | Responses: {challenge['responses_count']}")
                    print()
            else:
                print(f"❌ Failed to fetch challenges: {response.status_code}")
                
        except Exception as e:
            print(f"❌ Error fetching challenges: {e}")

async def check_miner_performance(challenge_id: str):
    """Check miner performance for a specific challenge"""
    print(f"🎯 Checking miner performance for challenge {challenge_id}...")
    
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            response = await client.get(
                f"https://api.scorevision.io/api/challenges/{challenge_id}/leaderboard",
                params={"limit": 1000}
            )
            
            if response.status_code == 200:
                data = response.json()
                entries = data.get("entries", [])
                
                print(f"📊 Challenge {challenge_id} Leaderboard:")
                print(f"   Game: {data.get('home_team', 'Unknown')} vs {data.get('away_team', 'Unknown')}")
                print(f"   Total miners: {data.get('total_miners', 0)}")
                print()
                
                # Find our miner
                our_entry = None
                for entry in entries:
                    if entry.get("miner_hotkey") == MINER_HOTKEY:
                        our_entry = entry
                        break
                
                if our_entry:
                    rank = entries.index(our_entry) + 1
                    print(f"🏆 OUR MINER RESULTS:")
                    print(f"   Rank: #{rank} out of {len(entries)}")
                    print(f"   Eval Score: {our_entry.get('eval_score', 0):.3f}")
                    print(f"   Speed Score: {our_entry.get('speed_score', 0):.3f}")
                    print(f"   Total Score: {our_entry.get('total_score', 0):.3f}")
                    print(f"   Processing Time: {our_entry.get('processing_time', 0):.2f}s")
                    print(f"   Submitted: {our_entry.get('submitted_at', 'Unknown')}")
                    
                    # Performance analysis
                    if rank == 1:
                        print("   🏆 RANK #1! EXCELLENT PERFORMANCE!")
                    elif rank <= 3:
                        print("   🥇 TOP 3! Great performance!")
                    elif rank <= 10:
                        print("   🥈 TOP 10! Good performance!")
                    else:
                        print("   📈 Room for improvement - keep optimizing!")
                else:
                    print("❌ Our miner not found in this challenge's results")
                    print("   This could mean:")
                    print("   - Results are still being processed")
                    print("   - Our miner didn't participate in this challenge")
                    print("   - There was an issue with our submission")
                
                # Show top 5 performers
                if entries:
                    print(f"\n🏅 TOP 5 PERFORMERS:")
                    for i, entry in enumerate(entries[:5]):
                        print(f"   #{i+1}: {entry.get('miner_hotkey', 'Unknown')[:20]}... - Score: {entry.get('total_score', 0):.3f}")
                        
            else:
                print(f"❌ Failed to fetch leaderboard: {response.status_code}")
                
        except Exception as e:
            print(f"❌ Error fetching leaderboard: {e}")

async def main():
    print("🚀 Score Vision Miner Performance Checker")
    print("=" * 50)
    
    # Check recent challenges
    await check_recent_challenges()
    
    # Check a few recent challenges for our miner
    recent_challenges = ["25635", "25757", "25397"]
    
    for challenge_id in recent_challenges:
        print("\n" + "=" * 50)
        await check_miner_performance(challenge_id)
        print()

if __name__ == "__main__":
    asyncio.run(main())
