"""
Enhanced Carbon Footprint Agent for Sustainable Living Advisor 🌍
------------------------------------------------------------------
Features:
✅ Accurate CO₂ emission calculations for Indian context
✅ Transport, energy, and diet impact analysis
✅ Personalized reduction strategies
✅ Comparison with national averages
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
class CarbonBreakdown(BaseModel):
    """Detailed carbon footprint breakdown"""
    transport_co2: Optional[float] = 0.0  # kg CO2/month
    energy_co2: Optional[float] = 0.0     # kg CO2/month
    diet_co2: Optional[float] = 0.0       # kg CO2/month
    total_co2: Optional[float] = 0.0      # kg CO2/month
    total_yearly: Optional[float] = 0.0   # kg CO2/year

class CarbonAnalysis(BaseModel):
    """Complete carbon footprint analysis"""
    breakdown: CarbonBreakdown
    comparison: str  # Comparison with average
    top_contributors: List[str]
    reduction_tips: List[str]
    potential_savings: Optional[float] = None  # kg CO2/month if tips followed

class CarbonState(TypedDict):
    """State for carbon footprint workflow"""
    user_input: str
    city: Optional[str]
    daily_travel_km: Optional[float]
    transport_mode: Optional[str]
    electricity_usage: Optional[float]
    diet_type: Optional[str]
    household_size: Optional[int]
    
    # Outputs
    analysis: Optional[str]
    breakdown: Optional[Dict[str, float]]
    reduction_tips: Optional[List[str]]
    comparison: Optional[str]
    error: Optional[str]

# =============== LLM Initialization ===============
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.4,
    google_api_key=GEMINI_API_KEY
)

# =============== Emission Calculation Functions ===============

def calculate_transport_emissions(
    daily_km: float,
    transport_mode: str,
    days_per_month: int = 26
) -> float:
    """
    Calculate monthly transport CO2 emissions (kg CO2/month)
    Based on average Indian vehicle emission factors
    """
    # Emission factors (kg CO2 per km)
    emission_factors = {
        "petrol car": 0.17,
        "diesel car": 0.15,
        "petrol bike": 0.08,
        "diesel bike": 0.07,
        "motorcycle": 0.08,
        "scooter": 0.07,
        "auto rickshaw": 0.09,
        "bus": 0.04,
        "metro": 0.02,
        "train": 0.03,
        "electric vehicle": 0.05,
        "ev": 0.05,
        "bicycle": 0.0,
        "walking": 0.0,
        "walk": 0.0
    }
    
    # Find matching transport mode
    mode_lower = transport_mode.lower()
    factor = 0.12  # default if not found
    
    for key, value in emission_factors.items():
        if key in mode_lower:
            factor = value
            break
    
    monthly_emissions = daily_km * factor * days_per_month
    return round(monthly_emissions, 2)

def calculate_energy_emissions(electricity_kwh: float) -> float:
    """
    Calculate monthly electricity CO2 emissions (kg CO2/month)
    Indian grid average: ~0.82 kg CO2 per kWh
    """
    emission_factor = 0.82  # kg CO2 per kWh (India average)
    return round(electricity_kwh * emission_factor, 2)

def calculate_diet_emissions(diet_type: str, household_size: int = 1) -> float:
    """
    Calculate monthly diet CO2 emissions (kg CO2/month per person)
    Based on Indian dietary patterns
    """
    # Monthly emissions per person (kg CO2/month)
    diet_emissions = {
        "veg": 50,
        "vegetarian": 50,
        "vegan": 40,
        "non-veg": 85,
        "non vegetarian": 85,
        "mixed": 70,
        "eggetarian": 55
    }
    
    diet_lower = diet_type.lower()
    per_person = 70  # default mixed
    
    for key, value in diet_emissions.items():
        if key in diet_lower:
            per_person = value
            break
    
    return round(per_person * household_size, 2)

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

# =============== Core Analysis Function ===============
def analyze_carbon_footprint(state: CarbonState) -> Dict[str, Any]:
    """Comprehensive carbon footprint analysis"""
    
    # Extract parameters with defaults
    daily_travel_km = state.get("daily_travel_km", 10.0)
    transport_mode = state.get("transport_mode", "petrol car")
    electricity_usage = state.get("electricity_usage", 200.0)
    diet_type = state.get("diet_type", "mixed")
    household_size = state.get("household_size", 1)
    city = state.get("city", "your city")
    
    # Calculate emissions
    transport_co2 = calculate_transport_emissions(daily_travel_km, transport_mode)
    energy_co2 = calculate_energy_emissions(electricity_usage)
    diet_co2 = calculate_diet_emissions(diet_type, household_size)
    
    total_monthly = transport_co2 + energy_co2 + diet_co2
    total_yearly = total_monthly * 12
    
    breakdown = {
        "transport_co2": transport_co2,
        "energy_co2": energy_co2,
        "diet_co2": diet_co2,
        "total_monthly": round(total_monthly, 2),
        "total_yearly": round(total_yearly, 2)
    }
    
    # Get AI-powered insights and tips
    prompt = f"""You are a Carbon Footprint Analysis Expert specializing in Indian sustainability.

**User Profile:**
- Location: {city}
- Daily Travel: {daily_travel_km} km via {transport_mode}
- Electricity Usage: {electricity_usage} kWh/month
- Diet Type: {diet_type}
- Household Size: {household_size}

**Calculated Emissions:**
- Transport: {transport_co2} kg CO₂/month
- Energy: {energy_co2} kg CO₂/month
- Diet: {diet_co2} kg CO₂/month
- **Total: {total_monthly} kg CO₂/month ({total_yearly} kg/year)**

**Context:** Average Indian carbon footprint is ~1,900 kg CO₂/year per person.

**Task:** Provide analysis in JSON format:
{{
  "comparison": "Brief comparison with average Indian (1-2 sentences)",
  "top_contributors": ["Top 2-3 emission sources in order"],
  "reduction_tips": [
    "Specific tip 1 for {transport_mode} (with impact estimate)",
    "Specific tip 2 for energy in {city}",
    "Specific tip 3 for {diet_type} diet",
    "Specific tip 4 (general lifestyle)",
    "Specific tip 5 (easy quick win)"
  ],
  "potential_savings": 150
}}

Make tips:
1. Specific to user's context ({city}, {transport_mode}, {diet_type})
2. Actionable and realistic for India
3. Include estimated CO₂ savings where possible
4. Mix of immediate actions and long-term changes

JSON only, no explanation:"""

    try:
        response = llm.invoke(prompt)
        parsed = extract_json_from_response(response.content)
        
        if parsed:
            return {
                "breakdown": breakdown,
                "comparison": parsed.get("comparison", ""),
                "top_contributors": parsed.get("top_contributors", []),
                "reduction_tips": parsed.get("reduction_tips", []),
                "potential_savings": parsed.get("potential_savings", 0)
            }
        else:
            # Fallback
            return {
                "breakdown": breakdown,
                "comparison": f"Your footprint is {total_yearly} kg CO₂/year. Average Indian footprint is 1,900 kg/year.",
                "top_contributors": ["Transport", "Energy", "Diet"],
                "reduction_tips": [
                    "Consider carpooling or public transport for daily commute",
                    "Switch to LED bulbs and 5-star rated appliances",
                    "Reduce meat consumption to 2-3 days per week",
                    "Unplug electronics when not in use",
                    "Use natural ventilation instead of AC when possible"
                ],
                "potential_savings": round(total_monthly * 0.3, 2)
            }
    
    except Exception as e:
        print(f"⚠️ LLM error: {str(e)}, using calculation-based response")
        return {
            "breakdown": breakdown,
            "comparison": f"Total footprint: {total_yearly} kg CO₂/year",
            "top_contributors": ["Transport", "Energy", "Diet"],
            "reduction_tips": ["Switch to public transport", "Use energy-efficient appliances"],
            "potential_savings": 0,
            "error": str(e)
        }

# =============== Graph Nodes ===============
def carbon_analysis_node(state: CarbonState) -> CarbonState:
    """Perform carbon footprint analysis"""
    print(f"\n🌍 Analyzing carbon footprint...")
    print(f"   📍 City: {state.get('city', 'Not specified')}")
    print(f"   🚗 Transport: {state.get('daily_travel_km', 0)} km/day via {state.get('transport_mode', 'unknown')}")
    print(f"   ⚡ Electricity: {state.get('electricity_usage', 0)} kWh/month")
    print(f"   🍽️ Diet: {state.get('diet_type', 'Not specified')}")
    
    try:
        result = analyze_carbon_footprint(state)
        
        state["breakdown"] = result["breakdown"]
        state["comparison"] = result["comparison"]
        state["reduction_tips"] = result["reduction_tips"]
        
        # Build analysis text
        breakdown = result["breakdown"]
        analysis_text = f"""
📊 **Your Carbon Footprint Analysis**

**Monthly Breakdown:**
  🚗 Transport: {breakdown['transport_co2']} kg CO₂
  ⚡ Energy: {breakdown['energy_co2']} kg CO₂
  🍽️ Diet: {breakdown['diet_co2']} kg CO₂
  ━━━━━━━━━━━━━━━━━━━━━━━━━
  📈 Total: {breakdown['total_monthly']} kg CO₂/month
  📅 Yearly: {breakdown['total_yearly']} kg CO₂/year

**Context:** {result['comparison']}

**Top Contributors:**
{chr(10).join(f"  • {contrib}" for contrib in result['top_contributors'])}

**Reduction Strategies:**
{chr(10).join(f"  {i+1}. {tip}" for i, tip in enumerate(result['reduction_tips']))}

💡 **Potential Impact:** Following these tips could save ~{result.get('potential_savings', 0)} kg CO₂/month!
"""
        
        state["analysis"] = analysis_text
        print("✅ Carbon footprint analysis complete")
        
    except Exception as e:
        state["error"] = f"Analysis error: {str(e)}"
        state["analysis"] = f"Unable to complete analysis: {str(e)}"
        print(f"❌ {state['error']}")
    
    return state

def display_carbon_results_node(state: CarbonState) -> CarbonState:
    """Display formatted carbon analysis results"""
    print("\n" + "="*70)
    print("🌍 CARBON FOOTPRINT ANALYSIS & REDUCTION PLAN")
    print("="*70)
    
    if state.get("error"):
        print(f"\n⚠️ Error: {state['error']}")
    
    print(state.get("analysis", "No analysis available"))
    
    print("="*70 + "\n")
    
    return state

# =============== Graph Construction ===============
def build_carbon_graph():
    """Build carbon footprint analysis workflow"""
    graph = StateGraph(CarbonState)
    
    graph.add_node("carbon_analysis", carbon_analysis_node)
    graph.add_node("display_results", display_carbon_results_node)
    
    graph.add_edge("carbon_analysis", "display_results")
    graph.add_edge("display_results", END)
    
    graph.set_entry_point("carbon_analysis")
    
    return graph.compile()

# =============== Integration Function ===============
def run_carbon_agent(parsed_intent: dict) -> dict:
    """
    Run carbon footprint agent with parsed intent from Intent Parser
    
    Args:
        parsed_intent: Dictionary containing 'entities' with user profile
        
    Returns:
        Dictionary with carbon analysis results
    """
    entities = parsed_intent.get("entities", {})
    
    initial_state = {
        "user_input": parsed_intent.get("original_query", "Analyze my carbon footprint"),
        "city": entities.get("city"),
        "daily_travel_km": entities.get("daily_travel_km", 10.0),
        "transport_mode": entities.get("transport_mode", "car"),
        "electricity_usage": entities.get("electricity_usage", 200.0),
        "diet_type": entities.get("diet_type", "mixed"),
        "household_size": entities.get("household_size", 1)
    }
    
    flow = build_carbon_graph()
    result = flow.invoke(initial_state)
    
    return {
        "breakdown": result.get("breakdown"),
        "comparison": result.get("comparison"),
        "reduction_tips": result.get("reduction_tips"),
        "analysis": result.get("analysis")
    }

# =============== Standalone Execution ===============
def main():
    """Run agent independently for testing"""
    print("\n" + "="*70)
    print("🌍 CARBON FOOTPRINT AGENT — Emission Analysis & Reduction")
    print("="*70 + "\n")
    
    flow = build_carbon_graph()
    
    while True:
        try:
            user_query = input("💬 Describe your lifestyle (or 'quit' to exit): ").strip()
            
            if user_query.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Thank you for caring about your carbon footprint!\n")
                break
            
            if not user_query:
                print("⚠️ Please enter a valid query.\n")
                continue
            
            # Get user inputs
            print("\n📋 Let's gather some information:")
            city = input("📍 City: ").strip() or "Mumbai"
            
            try:
                daily_km = float(input("🚗 Daily travel (km): ") or "15")
            except:
                daily_km = 15.0
            
            transport = input("🚗 Transport mode (car/bike/bus/metro): ").strip() or "car"
            
            try:
                electricity = float(input("⚡ Monthly electricity (kWh): ") or "250")
            except:
                electricity = 250.0
            
            diet = input("🍽️ Diet type (veg/non-veg/mixed): ").strip() or "mixed"
            
            try:
                household = int(input("👥 Household size: ") or "1")
            except:
                household = 1
            
            initial_state = {
                "user_input": user_query,
                "city": city,
                "daily_travel_km": daily_km,
                "transport_mode": transport,
                "electricity_usage": electricity,
                "diet_type": diet,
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