#!/usr/bin/env python3
"""
Performance Monitor for Score Vision Miner
Monitors and analyzes mining performance improvements
"""

import json
import time
import asyncio
import httpx
from datetime import datetime
from typing import Dict, List, Any, Optional
from loguru import logger
import torch

class PerformanceMonitor:
    def __init__(self, miner_hotkey: str = "5GKcjGgCP4LcwkSwHiALZ2edLUEkbx6EfAqNWftDLEVvh4wY"):
        self.miner_hotkey = miner_hotkey
        self.performance_history = []
        
    async def fetch_challenge_results(self, challenge_id: str) -> Optional[Dict[str, Any]]:
        """Fetch results for a specific challenge."""
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(
                    f"https://api.scorevision.io/api/challenges/{challenge_id}/leaderboard",
                    params={"limit": 1000}
                )
                
                if response.status_code == 200:
                    data = response.json()
                    entries = data.get("entries", [])
                    
                    # Find our miner
                    for entry in entries:
                        if entry.get("miner_hotkey") == self.miner_hotkey:
                            return {
                                "challenge_id": challenge_id,
                                "total_miners": data.get("total_miners", 0),
                                "our_rank": entries.index(entry) + 1,
                                "eval_score": entry.get("eval_score", 0),
                                "speed_score": entry.get("speed_score", 0),
                                "processing_time": entry.get("processing_time", 0),
                                "total_score": entry.get("total_score", 0),
                                "submitted_at": entry.get("submitted_at", "")
                            }
                return None
                
        except Exception as e:
            logger.error(f"Error fetching results for challenge {challenge_id}: {str(e)}")
            return None
    
    def analyze_performance(self, results: Dict[str, Any]) -> Dict[str, str]:
        """Analyze performance and provide recommendations."""
        analysis = {}
        
        # Speed analysis
        if results["speed_score"] == 0.0:
            analysis["speed"] = "❌ CRITICAL: Timeout detected - check processing pipeline"
        elif results["speed_score"] < 0.3:
            analysis["speed"] = "⚠️ VERY SLOW: Processing time too high - optimize batch size"
        elif results["speed_score"] < 0.7:
            analysis["speed"] = "⚠️ SLOW: Consider reducing image size or batch size"
        elif results["speed_score"] < 0.9:
            analysis["speed"] = "✅ GOOD: Speed is acceptable"
        else:
            analysis["speed"] = "🏆 EXCELLENT: Speed is optimal"
        
        # Accuracy analysis
        if results["eval_score"] < 0.3:
            analysis["accuracy"] = "❌ CRITICAL: Very low accuracy - check model quality"
        elif results["eval_score"] < 0.6:
            analysis["accuracy"] = "⚠️ LOW: Increase confidence thresholds"
        elif results["eval_score"] < 0.8:
            analysis["accuracy"] = "📊 MEDIUM: Good accuracy, room for improvement"
        elif results["eval_score"] < 0.9:
            analysis["accuracy"] = "✅ HIGH: Excellent accuracy"
        else:
            analysis["accuracy"] = "🏆 PERFECT: Outstanding accuracy"
        
        # Overall ranking
        rank = results["our_rank"]
        total = results["total_miners"]
        percentile = (total - rank + 1) / total * 100
        
        if percentile >= 90:
            analysis["ranking"] = "🏆 TOP 10%: Excellent performance"
        elif percentile >= 75:
            analysis["ranking"] = "🥇 TOP 25%: Great performance"
        elif percentile >= 50:
            analysis["ranking"] = "🥈 TOP 50%: Good performance"
        else:
            analysis["ranking"] = "📈 BOTTOM 50%: Needs improvement"
        
        return analysis
    
    def get_optimization_recommendations(self, results: Dict[str, Any]) -> List[str]:
        """Get specific optimization recommendations."""
        recommendations = []
        
        # Speed recommendations
        if results["speed_score"] < 0.7:
            if results["processing_time"] > 10:
                recommendations.append("🔧 Reduce batch size from 512 to 256 for faster processing")
                recommendations.append("🔧 Consider reducing image size from 640 to 512")
            elif results["processing_time"] > 5:
                recommendations.append("🔧 Optimize GPU memory management")
                recommendations.append("🔧 Enable more aggressive FP16 optimization")
        
        # Accuracy recommendations
        if results["eval_score"] < 0.8:
            if results["eval_score"] < 0.6:
                recommendations.append("🎯 Increase confidence thresholds: player=0.3, ball=0.2, pitch=0.4")
                recommendations.append("🎯 Increase minimum detection sizes for better quality")
            else:
                recommendations.append("🎯 Fine-tune IoU thresholds for better NMS")
                recommendations.append("🎯 Optimize ByteTrack parameters for consistency")
        
        # General recommendations
        if results["total_score"] < 0.8:
            recommendations.append("⚡ Enable torch.compile() for model optimization")
            recommendations.append("⚡ Use TensorRT optimization for CUDA")
            recommendations.append("⚡ Implement model quantization for faster inference")
        
        return recommendations
    
    async def monitor_challenge(self, challenge_id: str):
        """Monitor a specific challenge and provide analysis."""
        logger.info(f"🔍 Monitoring challenge {challenge_id}...")
        
        # Wait for results to be available
        max_attempts = 30
        for attempt in range(max_attempts):
            results = await self.fetch_challenge_results(challenge_id)
            if results:
                break
            logger.info(f"⏳ Waiting for results... (attempt {attempt + 1}/{max_attempts})")
            await asyncio.sleep(10)
        
        if not results:
            logger.error(f"❌ Could not fetch results for challenge {challenge_id}")
            return
        
        # Store in history
        self.performance_history.append(results)
        
        # Analyze performance
        analysis = self.analyze_performance(results)
        recommendations = self.get_optimization_recommendations(results)
        
        # Print results
        print("\n" + "="*80)
        print(f"📊 CHALLENGE {challenge_id} PERFORMANCE ANALYSIS")
        print("="*80)
        print(f"Rank: #{results['our_rank']}/{results['total_miners']}")
        print(f"Eval Score: {results['eval_score']:.4f}")
        print(f"Speed Score: {results['speed_score']:.4f}")
        print(f"Total Score: {results['total_score']:.4f}")
        print(f"Processing Time: {results['processing_time']:.2f}s")
        print(f"Submitted: {results['submitted_at']}")
        
        print("\n📈 ANALYSIS:")
        for category, message in analysis.items():
            print(f"  {category.title()}: {message}")
        
        if recommendations:
            print("\n🔧 OPTIMIZATION RECOMMENDATIONS:")
            for rec in recommendations:
                print(f"  {rec}")
        
        print("="*80)
        
        return results
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get summary of all monitored challenges."""
        if not self.performance_history:
            return {"error": "No performance data available"}
        
        total_challenges = len(self.performance_history)
        avg_eval_score = sum(r["eval_score"] for r in self.performance_history) / total_challenges
        avg_speed_score = sum(r["speed_score"] for r in self.performance_history) / total_challenges
        avg_total_score = sum(r["total_score"] for r in self.performance_history) / total_challenges
        avg_processing_time = sum(r["processing_time"] for r in self.performance_history) / total_challenges
        avg_rank = sum(r["our_rank"] for r in self.performance_history) / total_challenges
        
        timeouts = sum(1 for r in self.performance_history if r["speed_score"] == 0.0)
        top_10 = sum(1 for r in self.performance_history if r["our_rank"] <= 10)
        
        return {
            "total_challenges": total_challenges,
            "avg_eval_score": avg_eval_score,
            "avg_speed_score": avg_speed_score,
            "avg_total_score": avg_total_score,
            "avg_processing_time": avg_processing_time,
            "avg_rank": avg_rank,
            "timeouts": timeouts,
            "top_10_ranks": top_10,
            "success_rate": (total_challenges - timeouts) / total_challenges
        }
    
    def print_summary(self):
        """Print performance summary."""
        summary = self.get_performance_summary()
        
        if "error" in summary:
            print(f"Error: {summary['error']}")
            return
        
        print("\n" + "="*60)
        print("📊 PERFORMANCE SUMMARY")
        print("="*60)
        print(f"Total Challenges: {summary['total_challenges']}")
        print(f"Average Eval Score: {summary['avg_eval_score']:.4f}")
        print(f"Average Speed Score: {summary['avg_speed_score']:.4f}")
        print(f"Average Total Score: {summary['avg_total_score']:.4f}")
        print(f"Average Processing Time: {summary['avg_processing_time']:.2f}s")
        print(f"Average Rank: {summary['avg_rank']:.1f}")
        print(f"Timeouts: {summary['timeouts']}")
        print(f"Top 10 Ranks: {summary['top_10_ranks']}")
        print(f"Success Rate: {summary['success_rate']:.1%}")
        print("="*60)

async def main():
    """Main function for testing the performance monitor."""
    monitor = PerformanceMonitor()
    
    # Test with challenge 26173
    challenge_id = "26173"
    await monitor.monitor_challenge(challenge_id)
    
    # Print summary
    monitor.print_summary()

if __name__ == "__main__":
    asyncio.run(main())
