"""
Enhanced Energy Saving Agent for Sustainable Living Advisor ⚡
--------------------------------------------------------------
Features:
✅ Electricity usage analysis and benchmarking
✅ Appliance-specific recommendations
✅ Cost savings calculations (Indian electricity rates)
✅ Payback period analysis for investments
✅ Solar power feasibility assessment
✅ Seasonal optimization tips for Indian climate
✅ Integration with Intent Parser

Requires:
    pip install langchain-google-genai langgraph python-dotenv pydantic
"""

import os
import json
import re
from dotenv import load_dotenv
from typing import TypedDict, Optional, Dict, Any, List
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

# =============== Configuration ===============
load_dotenv()
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("❌ GOOGLE_API_KEY not found. Please set it in your .env file.")

# =============== Data Models ===============
class EnergyBreakdown(BaseModel):
    """Estimated energy consumption breakdown"""
    lighting: Optional[float] = 0.0      # kWh/month
    cooling: Optional[float] = 0.0       # kWh/month (AC, fans)
    heating: Optional[float] = 0.0       # kWh/month (geyser)
    appliances: Optional[float] = 0.0    # kWh/month (fridge, TV, etc.)
    other: Optional[float] = 0.0         # kWh/month
    total: Optional[float] = 0.0         # kWh/month

class EnergySavingTip(BaseModel):
    """Individual energy saving recommendation"""
    category: str
    tip: str
    monthly_savings_kwh: Optional[float] = None
    monthly_savings_inr: Optional[float] = None
    investment_required: Optional[float] = None
    payback_months: Optional[int] = None

class EnergyAnalysis(BaseModel):
    """Complete energy analysis"""
    current_usage: float                 # kWh/month
    benchmark: str                       # Comparison with average
    breakdown: Optional[EnergyBreakdown] = None
    tips: List[EnergySavingTip]
    total_potential_savings_kwh: float
    total_potential_savings_inr: float

class EnergyState(TypedDict):
    """State for energy saving workflow"""
    user_input: str
    city: Optional[str]
    electricity_usage: Optional[float]
    household_size: Optional[int]
    monthly_bill: Optional[float]
    
    # Outputs
    analysis: Optional[str]
    breakdown: Optional[Dict[str, float]]
    energy_tips: Optional[List[str]]
    savings_estimate: Optional[str]
    benchmark: Optional[str]
    error: Optional[str]

# =============== LLM Initialization ===============
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.4,
    google_api_key=GEMINI_API_KEY
)

# =============== Constants & Benchmarks ===============

# Average electricity rates in India (₹/kWh)
ELECTRICITY_RATES = {
    "residential_avg": 6.5,  # National average
    "mumbai": 7.5,
    "delhi": 6.0,
    "bangalore": 7.0,
    "chennai": 5.5,
    "kolkata": 6.5,
    "hyderabad": 6.8,
    "pune": 7.2,
    "ahmedabad": 5.8,
    "jaipur": 6.2
}

# Average household consumption (kWh/month)
CONSUMPTION_BENCHMARKS = {
    "1_person": {"low": 50, "avg": 90, "high": 150},
    "2_person": {"low": 100, "avg": 150, "high": 250},
    "3_person": {"low": 150, "avg": 220, "high": 350},
    "4_person": {"low": 200, "avg": 280, "high": 450},
    "5_person": {"low": 250, "avg": 350, "high": 550}
}

# Typical appliance consumption (kWh/month)
APPLIANCE_CONSUMPTION = {
    "ac_1ton": 150,          # Running 8 hrs/day
    "ceiling_fan": 12,       # Running 12 hrs/day
    "led_bulb": 1.5,         # 10W, 5 hrs/day
    "cfl_bulb": 3,           # 20W, 5 hrs/day
    "tube_light": 8,         # 40W, 6 hrs/day
    "refrigerator": 60,      # 3-star rated
    "washing_machine": 15,   # 2 loads/week
    "geyser": 100,           # 2 hrs/day winter
    "tv_led": 20,            # 4 hrs/day
    "microwave": 12,         # 30 min/day
    "water_purifier": 15,    # 24/7
    "iron": 12,              # 1 hr/week
    "laptop": 8,             # 6 hrs/day
    "wifi_router": 5         # 24/7
}

# =============== Utility Functions ===============
def extract_json_from_response(text: str) -> Optional[dict]:
    """Extract JSON from LLM response"""
    # Try code block
    json_pattern = r'```(?:json)?\s*(\{.*?\})\s*```'
    match = re.search(json_pattern, text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except:
            pass
    
    # Try raw JSON
    json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    match = re.search(json_pattern, text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except:
            pass
    
    return None

def get_electricity_rate(city: str) -> float:
    """Get electricity rate for city"""
    city_lower = city.lower() if city else ""
    
    for city_key, rate in ELECTRICITY_RATES.items():
        if city_key in city_lower:
            return rate
    
    return ELECTRICITY_RATES["residential_avg"]

def get_benchmark(household_size: int, current_usage: float) -> str:
    """Compare current usage with benchmarks"""
    size_key = f"{min(household_size, 5)}_person"
    
    if size_key not in CONSUMPTION_BENCHMARKS:
        return f"Your usage: {current_usage} kWh/month"
    
    benchmark = CONSUMPTION_BENCHMARKS[size_key]
    
    if current_usage < benchmark["low"]:
        return f"Excellent! Your usage ({current_usage} kWh) is well below average ({benchmark['avg']} kWh) for {household_size} people."
    elif current_usage <= benchmark["avg"]:
        return f"Good! Your usage ({current_usage} kWh) is close to average ({benchmark['avg']} kWh) for {household_size} people."
    elif current_usage <= benchmark["high"]:
        return f"Above average. Your usage ({current_usage} kWh) exceeds the average ({benchmark['avg']} kWh) for {household_size} people."
    else:
        return f"High usage! Your consumption ({current_usage} kWh) is significantly above average ({benchmark['avg']} kWh) for {household_size} people."

def estimate_breakdown(total_usage: float, household_size: int, city: str) -> Dict[str, float]:
    """Estimate energy breakdown by category"""
    # Typical distribution for Indian households
    # These are rough estimates and will vary
    
    # Adjust for household size
    if household_size <= 2:
        distribution = {
            "cooling": 0.35,    # AC, fans (35%)
            "heating": 0.20,    # Geyser (20%)
            "lighting": 0.15,   # Lights (15%)
            "appliances": 0.25, # Fridge, TV, etc (25%)
            "other": 0.05       # Miscellaneous (5%)
        }
    else:
        distribution = {
            "cooling": 0.40,    # Higher AC usage
            "heating": 0.18,
            "lighting": 0.12,
            "appliances": 0.25,
            "other": 0.05
        }
    
    # Adjust for climate (cooling needs)
    hot_cities = ["chennai", "hyderabad", "mumbai", "ahmedabad"]
    if any(city_name in city.lower() for city_name in hot_cities):
        distribution["cooling"] += 0.05
        distribution["heating"] -= 0.05
    
    breakdown = {
        category: round(total_usage * percentage, 1)
        for category, percentage in distribution.items()
    }
    breakdown["total"] = total_usage
    
    return breakdown

# =============== Core Analysis Function ===============
def analyze_energy_usage(state: EnergyState) -> Dict[str, Any]:
    """Comprehensive energy usage analysis"""
    
    # Extract parameters
    electricity_usage = state.get("electricity_usage", 250.0)
    household_size = state.get("household_size", 1)
    city = state.get("city", "your city")
    
    # Calculate current cost
    rate = get_electricity_rate(city)
    current_bill = round(electricity_usage * rate, 2)
    
    # Get benchmark comparison
    benchmark = get_benchmark(household_size, electricity_usage)
    
    # Estimate breakdown
    breakdown = estimate_breakdown(electricity_usage, household_size, city)
    
    # Get AI-powered recommendations
    prompt = f"""You are an Energy Efficiency Expert specializing in Indian households.

**User Profile:**
- Location: {city}
- Monthly Usage: {electricity_usage} kWh
- Household Size: {household_size} people
- Current Bill: ~₹{current_bill}/month (at ₹{rate}/kWh)

**Usage Breakdown (estimated):**
- Cooling (AC/Fans): {breakdown['cooling']} kWh ({breakdown['cooling']/electricity_usage*100:.0f}%)
- Heating (Geyser): {breakdown['heating']} kWh ({breakdown['heating']/electricity_usage*100:.0f}%)
- Lighting: {breakdown['lighting']} kWh ({breakdown['lighting']/electricity_usage*100:.0f}%)
- Appliances: {breakdown['appliances']} kWh ({breakdown['appliances']/electricity_usage*100:.0f}%)

**Benchmark:** {benchmark}

**Task:** Provide energy saving recommendations in JSON format:
{{
  "tips": [
    {{
      "category": "Lighting",
      "tip": "Replace all incandescent/CFL bulbs with LED bulbs (15-20 bulbs typical)",
      "monthly_savings_kwh": 25,
      "monthly_savings_inr": 180,
      "investment_required": 1500,
      "payback_months": 8
    }},
    {{
      "category": "Cooling",
      "tip": "Specific AC optimization tip for {city} climate",
      "monthly_savings_kwh": 40,
      "monthly_savings_inr": 300,
      "investment_required": 0,
      "payback_months": 0
    }},
    {{
      "category": "Heating",
      "tip": "Geyser usage optimization",
      "monthly_savings_kwh": 20,
      "monthly_savings_inr": 150,
      "investment_required": 500,
      "payback_months": 3
    }},
    {{
      "category": "Appliances",
      "tip": "Appliance efficiency tip",
      "monthly_savings_kwh": 15,
      "monthly_savings_inr": 100,
      "investment_required": 0,
      "payback_months": 0
    }},
    {{
      "category": "Behavioral",
      "tip": "Easy behavioral change",
      "monthly_savings_kwh": 10,
      "monthly_savings_inr": 70,
      "investment_required": 0,
      "payback_months": 0
    }},
    {{
      "category": "Solar",
      "tip": "Solar panel feasibility for {city}",
      "monthly_savings_kwh": 100,
      "monthly_savings_inr": 750,
      "investment_required": 80000,
      "payback_months": 60
    }}
  ],
  "total_savings_kwh": 210,
  "total_savings_inr": 1550
}}

Make tips:
1. Specific to {city} (climate, availability)
2. Realistic for {household_size} people household
3. Include accurate investment costs and payback periods
4. Mix of zero-cost and investment-based solutions
5. Consider Indian brands/availability (e.g., "5-star BEE rated")

JSON only, no explanation:"""

    try:
        response = llm.invoke(prompt)
        parsed = extract_json_from_response(response.content)
        
        if parsed and "tips" in parsed:
            return {
                "breakdown": breakdown,
                "benchmark": benchmark,
                "tips": parsed["tips"],
                "total_savings_kwh": parsed.get("total_savings_kwh", 0),
                "total_savings_inr": parsed.get("total_savings_inr", 0),
                "current_bill": current_bill,
                "rate": rate
            }
        else:
            # Fallback recommendations
            fallback_tips = [
                {
                    "category": "Lighting",
                    "tip": "Replace all bulbs with LED lights (20W CFL → 9W LED)",
                    "monthly_savings_kwh": 20,
                    "monthly_savings_inr": round(20 * rate, 0),
                    "investment_required": 1200,
                    "payback_months": 8
                },
                {
                    "category": "Cooling",
                    "tip": f"Set AC to 24-25°C instead of 18-20°C in {city}",
                    "monthly_savings_kwh": 50,
                    "monthly_savings_inr": round(50 * rate, 0),
                    "investment_required": 0,
                    "payback_months": 0
                },
                {
                    "category": "Heating",
                    "tip": "Use geyser timer (heat only when needed, 30-45 mins before use)",
                    "monthly_savings_kwh": 25,
                    "monthly_savings_inr": round(25 * rate, 0),
                    "investment_required": 300,
                    "payback_months": 2
                },
                {
                    "category": "Appliances",
                    "tip": "Upgrade to 5-star BEE rated refrigerator and AC",
                    "monthly_savings_kwh": 40,
                    "monthly_savings_inr": round(40 * rate, 0),
                    "investment_required": 30000,
                    "payback_months": 36
                },
                {
                    "category": "Behavioral",
                    "tip": "Unplug devices when not in use (phantom load = 10% of bill)",
                    "monthly_savings_kwh": round(electricity_usage * 0.1, 0),
                    "monthly_savings_inr": round(current_bill * 0.1, 0),
                    "investment_required": 0,
                    "payback_months": 0
                }
            ]
            
            total_savings = sum(tip["monthly_savings_kwh"] for tip in fallback_tips)
            
            return {
                "breakdown": breakdown,
                "benchmark": benchmark,
                "tips": fallback_tips,
                "total_savings_kwh": total_savings,
                "total_savings_inr": round(total_savings * rate, 0),
                "current_bill": current_bill,
                "rate": rate
            }
    
    except Exception as e:
        print(f"⚠️ LLM error: {str(e)}, using fallback")
        return {
            "breakdown": breakdown,
            "benchmark": benchmark,
            "tips": [],
            "total_savings_kwh": 0,
            "total_savings_inr": 0,
            "current_bill": current_bill,
            "rate": rate,
            "error": str(e)
        }

# =============== Graph Nodes ===============
def energy_analysis_node(state: EnergyState) -> EnergyState:
    """Perform energy usage analysis"""
    print(f"\n⚡ Analyzing energy usage...")
    print(f"   📍 City: {state.get('city', 'Not specified')}")
    print(f"   🔌 Usage: {state.get('electricity_usage', 0)} kWh/month")
    print(f"   👥 Household: {state.get('household_size', 1)} people")
    
    try:
        result = analyze_energy_usage(state)
        
        state["breakdown"] = result["breakdown"]
        state["benchmark"] = result["benchmark"]
        state["savings_estimate"] = f"₹{result['total_savings_inr']}/month"
        
        # Build tips list
        tips_formatted = []
        for tip in result["tips"]:
            tip_text = f"[{tip['category']}] {tip['tip']}"
            if tip.get('monthly_savings_inr'):
                tip_text += f" → Save ₹{tip['monthly_savings_inr']}/month"
            if tip.get('investment_required') and tip['investment_required'] > 0:
                tip_text += f" (Investment: ₹{tip['investment_required']}, Payback: {tip['payback_months']} months)"
            tips_formatted.append(tip_text)
        
        state["energy_tips"] = tips_formatted
        
        # Build comprehensive analysis text
        breakdown = result["breakdown"]
        analysis_text = f"""
📊 **Your Energy Usage Analysis**

**Current Consumption:** {breakdown['total']} kWh/month
**Current Bill:** ~₹{result['current_bill']}/month (at ₹{result['rate']}/kWh)

**Benchmark:** {result['benchmark']}

**Usage Breakdown:**
  💡 Lighting: {breakdown['lighting']} kWh ({breakdown['lighting']/breakdown['total']*100:.0f}%)
  ❄️ Cooling: {breakdown['cooling']} kWh ({breakdown['cooling']/breakdown['total']*100:.0f}%)
  🔥 Heating: {breakdown['heating']} kWh ({breakdown['heating']/breakdown['total']*100:.0f}%)
  📺 Appliances: {breakdown['appliances']} kWh ({breakdown['appliances']/breakdown['total']*100:.0f}%)
  ⚙️ Other: {breakdown['other']} kWh ({breakdown['other']/breakdown['total']*100:.0f}%)

**Energy Saving Recommendations:**
{chr(10).join(f"  {i+1}. {tip}" for i, tip in enumerate(tips_formatted))}

💰 **Total Potential Savings:**
   • {result['total_savings_kwh']} kWh/month
   • ₹{result['total_savings_inr']}/month
   • ₹{result['total_savings_inr'] * 12}/year
   • {result['total_savings_kwh']/breakdown['total']*100:.0f}% reduction in consumption!
"""
        
        state["analysis"] = analysis_text
        print("✅ Energy analysis complete")
        
    except Exception as e:
        state["error"] = f"Analysis error: {str(e)}"
        state["analysis"] = f"Unable to complete analysis: {str(e)}"
        print(f"❌ {state['error']}")
    
    return state

def display_energy_results_node(state: EnergyState) -> EnergyState:
    """Display formatted energy analysis results"""
    print("\n" + "="*70)
    print("⚡ ENERGY SAVING ANALYSIS & RECOMMENDATIONS")
    print("="*70)
    
    if state.get("error"):
        print(f"\n⚠️ Error: {state['error']}")
    
    print(state.get("analysis", "No analysis available"))
    
    print("="*70 + "\n")
    
    return state

# =============== Graph Construction ===============
def build_energy_graph():
    """Build energy saving analysis workflow"""
    graph = StateGraph(EnergyState)
    
    graph.add_node("energy_analysis", energy_analysis_node)
    graph.add_node("display_results", display_energy_results_node)
    
    graph.add_edge("energy_analysis", "display_results")
    graph.add_edge("display_results", END)
    
    graph.set_entry_point("energy_analysis")
    
    return graph.compile()

# =============== Integration Function ===============
def run_energy_agent(parsed_intent: dict) -> dict:
    """
    Run energy saving agent with parsed intent from Intent Parser
    
    Args:
        parsed_intent: Dictionary containing 'entities' with user profile
        
    Returns:
        Dictionary with energy analysis results
    """
    entities = parsed_intent.get("entities", {})
    
    initial_state = {
        "user_input": parsed_intent.get("original_query", "How to save energy?"),
        "city": entities.get("city", "your city"),
        "electricity_usage": entities.get("electricity_usage", 250.0),
        "household_size": entities.get("household_size", 1)
    }
    
    flow = build_energy_graph()
    result = flow.invoke(initial_state)
    
    return {
        "breakdown": result.get("breakdown"),
        "benchmark": result.get("benchmark"),
        "energy_tips": result.get("energy_tips"),
        "savings_estimate": result.get("savings_estimate"),
        "analysis": result.get("analysis")
    }

# =============== Standalone Execution ===============
def main():
    """Run agent independently for testing"""
    print("\n" + "="*70)
    print("⚡ ENERGY SAVING AGENT — Electricity Usage Analysis")
    print("="*70 + "\n")
    
    flow = build_energy_graph()
    
    while True:
        try:
            user_query = input("💬 Describe your energy concern (or 'quit' to exit): ").strip()
            
            if user_query.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Thank you for choosing energy efficiency!\n")
                break
            
            if not user_query:
                print("⚠️ Please enter a valid query.\n")
                continue
            
            # Get user inputs
            print("\n📋 Let's gather some information:")
            city = input("📍 City: ").strip() or "Mumbai"
            
            try:
                electricity = float(input("⚡ Monthly electricity usage (kWh): ") or "250")
            except:
                electricity = 250.0
            
            try:
                household = int(input("👥 Household size: ") or "1")
            except:
                household = 1
            
            initial_state = {
                "user_input": user_query,
                "city": city,
                "electricity_usage": electricity,
                "household_size": household
            }
            
            # Run analysis
            flow.invoke(initial_state)
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!\n")
            break
        except Exception as e:
            print(f"\n❌ Unexpected error: {str(e)}\n")

if __name__ == "__main__":
    main()