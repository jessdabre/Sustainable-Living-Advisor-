"""
Streamlit Chat Frontend for Sustainable Living Assistant
---------------------------------------------------------
Enhanced with interactive map display for recycling centers
"""

import streamlit as st
import os
import json
import re
import requests
import time
from dotenv import load_dotenv
from typing import Dict, Any, List, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
import folium
from streamlit_folium import st_folium
import requests as req

# =============== Page Configuration ===============
st.set_page_config(
    page_title="🌿 Sustainable Living Advisor",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============== Custom CSS ===============
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E7D32;
        text-align: center;
        margin-bottom: 0.5rem;
        font-weight: bold;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 1rem;
        font-size: 1.1rem;
    }
    .chat-message {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin-left: 20%;
    }
    .assistant-message {
        background-color: #f0f2f6;
        color: #333;
        margin-right: 20%;
    }
    .location-card {
        background-color: #E3F2FD;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        border-left: 4px solid #2196F3;
    }
    .location-name {
        font-weight: bold;
        color: #1976D2;
        font-size: 1.1rem;
    }
    .location-distance {
        color: #FF5722;
        font-weight: bold;
    }
    .map-container {
        margin: 1rem 0;
        border-radius: 10px;
        overflow: hidden;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    .metric-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 8px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .stTextInput>div>div>input {
        border-radius: 20px;
    }
</style>
""", unsafe_allow_html=True)

# =============== Configuration ===============
load_dotenv()
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")

# Constants
ELECTRICITY_RATES = {
    "residential_avg": 6.5, "mumbai": 7.5, "delhi": 6.0, "bangalore": 7.0,
    "chennai": 5.5, "kolkata": 6.5, "hyderabad": 6.8, "pune": 7.2,
    "ahmedabad": 5.8, "jaipur": 6.2
}

CONSUMPTION_BENCHMARKS = {
    "1_person": {"low": 50, "avg": 90, "high": 150},
    "2_person": {"low": 100, "avg": 150, "high": 250},
    "3_person": {"low": 150, "avg": 220, "high": 350},
    "4_person": {"low": 200, "avg": 280, "high": 450},
    "5_person": {"low": 250, "avg": 350, "high": 550}
}

NOMINATIM_BASE_URL = "https://nominatim.openstreetmap.org"
OVERPASS_API_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.openstreetmap.ru/api/interpreter"
]
HEADERS = {"User-Agent": "SustainableLivingAdvisor/1.0 (Educational Project)"}

# Fallback data for major Indian cities
FALLBACK_RECYCLING_CENTERS = {
    "mumbai": [
        {"name": "Deonar Dumping Ground", "address": "Deonar, Mumbai", "lat": 19.0517, "lon": 72.9142},
        {"name": "BMC Waste Collection - Bandra", "address": "Bandra West, Mumbai", "lat": 19.0596, "lon": 72.8295},
        {"name": "Kabadiwalla Connect Hub", "address": "Goregaon, Mumbai", "lat": 19.1552, "lon": 72.8481},
    ],
    "delhi": [
        {"name": "Ghazipur Landfill", "address": "Ghazipur, Delhi", "lat": 28.6321, "lon": 77.3139},
        {"name": "EDMC Waste Collection - Mayur Vihar", "address": "Mayur Vihar, Delhi", "lat": 28.6089, "lon": 77.2988},
        {"name": "Nehru Place E-Waste Center", "address": "Nehru Place, Delhi", "lat": 28.5494, "lon": 77.2501},
    ],
    "bangalore": [
        {"name": "BBMP Dry Waste Collection Center", "address": "Domlur, Bangalore", "lat": 12.9611, "lon": 77.6387},
        {"name": "Hasiru Dala Waste Collection", "address": "Indiranagar, Bangalore", "lat": 12.9716, "lon": 77.6412},
        {"name": "Saahas Zero Waste Center", "address": "HSR Layout, Bangalore", "lat": 12.9116, "lon": 77.6473},
    ],
    "pune": [
        {"name": "PMC Waste Collection Center", "address": "Shivajinagar, Pune", "lat": 18.5304, "lon": 73.8567},
        {"name": "SWaCH Cooperative Hub", "address": "Kothrud, Pune", "lat": 18.5074, "lon": 73.8077},
    ],
    "chennai": [
        {"name": "Perungudi Dump Yard", "address": "Perungudi, Chennai", "lat": 12.9611, "lon": 80.2403},
        {"name": "Greater Chennai Corporation Waste Center", "address": "Anna Nagar, Chennai", "lat": 13.0850, "lon": 80.2101},
    ]
}

# =============== Initialize Session State ===============
if "messages" not in st.session_state:
    st.session_state.messages = []

if "ntfy_topic" not in st.session_state:
    st.session_state.ntfy_topic = "Sustain_Agent"  # Hardcoded topic

if "notification_sent" not in st.session_state:
    st.session_state.notification_sent = set()

if "llm" not in st.session_state:
    if not GEMINI_API_KEY:
        st.error("❌ GOOGLE_API_KEY not found in .env file")
        st.stop()
    st.session_state.llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.3,
        google_api_key=GEMINI_API_KEY
    )

# =============== Utility Functions ===============
def extract_json(text: str) -> Optional[dict]:
    """Extract JSON from text"""
    json_pattern = r'```(?:json)?\s*(\{.*?\})\s*```'
    match = re.search(json_pattern, text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except:
            pass
    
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
        return f"Excellent! Usage ({current_usage} kWh) is below average ({benchmark['avg']} kWh)"
    elif current_usage <= benchmark["avg"]:
        return f"Good! Usage ({current_usage} kWh) is close to average ({benchmark['avg']} kWh)"
    elif current_usage <= benchmark["high"]:
        return f"Above average. Usage ({current_usage} kWh) exceeds average ({benchmark['avg']} kWh)"
    else:
        return f"High usage! Consumption ({current_usage} kWh) is significantly above average ({benchmark['avg']} kWh)"

def geocode_location(city: str) -> Optional[Dict[str, float]]:
    """Get latitude and longitude for a city"""
    try:
        search_query = f"{city}, India"
        url = f"{NOMINATIM_BASE_URL}/search"
        params = {"q": search_query, "format": "json", "limit": 1}
        time.sleep(1)
        response = requests.get(url, params=params, headers=HEADERS, timeout=10)
        response.raise_for_status()
        data = response.json()
        if data and len(data) > 0:
            return {"lat": float(data[0]["lat"]), "lon": float(data[0]["lon"])}
        return None
    except:
        return None

def calculate_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance using Haversine formula"""
    from math import radians, sin, cos, sqrt, atan2
    R = 6371
    lat1_rad, lat2_rad = radians(lat1), radians(lat2)
    delta_lat, delta_lon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(delta_lat/2)**2 + cos(lat1_rad) * cos(lat2_rad) * sin(delta_lon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    return R * c

def get_fallback_centers(city_name: str, user_lat: float, user_lon: float) -> List[Dict[str, Any]]:
    """Get fallback recycling centers for major Indian cities"""
    city_key = city_name.lower().replace(" ", "")
    
    if city_key in FALLBACK_RECYCLING_CENTERS:
        centers = []
        for center_data in FALLBACK_RECYCLING_CENTERS[city_key]:
            distance = calculate_distance(user_lat, user_lon, center_data["lat"], center_data["lon"])
            centers.append({
                "name": center_data["name"],
                "address": center_data.get("address", "Address not available"),
                "lat": center_data["lat"],
                "lon": center_data["lon"],
                "distance_km": round(distance, 2)
            })
        centers.sort(key=lambda x: x["distance_km"])
        return centers
    return []

def find_nearby_recycling_centers(lat: float, lon: float, city_name: str = None, radius_km: float = 10.0) -> List[Dict[str, Any]]:
    """Find nearby recycling centers with improved timeout handling"""
    
    # Try fallback data first for known cities
    if city_name:
        fallback_centers = get_fallback_centers(city_name, lat, lon)
        if fallback_centers:
            return fallback_centers
    
    # Try Overpass API with multiple instances
    radius_m = int(radius_km * 1000)
    
    overpass_query = f"""
    [out:json][timeout:15];
    (
      node["amenity"="recycling"](around:{radius_m},{lat},{lon});
      node["amenity"="waste_disposal"](around:{radius_m},{lat},{lon});
    );
    out 20;
    """
    
    for api_url in OVERPASS_API_URLS:
        try:
            response = requests.post(api_url, data=overpass_query, headers=HEADERS, timeout=20)
            
            if response.status_code == 200:
                data = response.json()
                centers = []
                
                for element in data.get("elements", []):
                    if element["type"] != "node":
                        continue
                    
                    element_lat, element_lon = element["lat"], element["lon"]
                    distance = calculate_distance(lat, lon, element_lat, element_lon)
                    tags = element.get("tags", {})
                    name = tags.get("name", "Recycling Center")
                    
                    address_parts = []
                    for key in ["addr:street", "addr:city", "addr:postcode"]:
                        if key in tags:
                            address_parts.append(tags[key])
                    address = ", ".join(address_parts) if address_parts else "Address not available"
                    
                    centers.append({
                        "name": name,
                        "address": address,
                        "lat": element_lat,
                        "lon": element_lon,
                        "distance_km": round(distance, 2)
                    })
                
                if centers:
                    centers.sort(key=lambda x: x["distance_km"])
                    return centers[:10]
        except:
            continue
        time.sleep(0.5)
    
    # Return fallback if all APIs fail
    return get_fallback_centers(city_name, lat, lon) if city_name else []

def create_map(centers: List[Dict[str, Any]], user_lat: float, user_lon: float) -> folium.Map:
    """Create an interactive Folium map with recycling centers"""
    # Create map centered on user location
    m = folium.Map(
        location=[user_lat, user_lon],
        zoom_start=12,
        tiles='OpenStreetMap'
    )
    
    # Add user location marker
    folium.Marker(
        location=[user_lat, user_lon],
        popup="Your Location",
        tooltip="You are here",
        icon=folium.Icon(color='red', icon='home', prefix='fa')
    ).add_to(m)
    
    # Add recycling center markers
    for idx, center in enumerate(centers, 1):
        popup_html = f"""
        <div style="width: 200px;">
            <h4 style="margin: 0 0 10px 0; color: #2196F3;">{center['name']}</h4>
            <p style="margin: 5px 0;"><b>📍 Address:</b><br>{center['address']}</p>
            <p style="margin: 5px 0;"><b>📏 Distance:</b> {center['distance_km']} km</p>
        </div>
        """
        
        folium.Marker(
            location=[center['lat'], center['lon']],
            popup=folium.Popup(popup_html, max_width=250),
            tooltip=f"{center['name']} ({center['distance_km']} km)",
            icon=folium.Icon(color='green', icon='recycle', prefix='fa')
        ).add_to(m)
        
        # Add a circle around each center
        folium.Circle(
            location=[center['lat'], center['lon']],
            radius=500,  # 500 meters
            color='#4CAF50',
            fill=True,
            fillColor='#4CAF50',
            fillOpacity=0.1,
            weight=1
        ).add_to(m)
    
    return m

# =============== ntfy Notification Function ===============
def send_ntfy_notification(topic: str, center: Dict[str, Any], city: str) -> bool:
    """Send notification to phone via ntfy.sh"""
    if not topic or not center:
        st.error("Missing topic or center data")
        return False
    
    try:
        # Create notification message (ASCII only)
        title = f"Recycling Center in {city}"
        message = f"{center.get('name', 'Unknown')}\n\nAddress: {center.get('address', 'N/A')}\n\nDistance: {center.get('distance_km', 'N/A')} km"
        
        # Create Google Maps link for navigation
        lat = center.get('lat')
        lon = center.get('lon')
        
        if not lat or not lon:
            st.error("Missing coordinates")
            return False
            
        maps_link = f"https://www.google.com/maps/dir/?api=1&destination={lat},{lon}"
        
        # Send notification using ntfy - simplified
        response = req.post(
            f"https://ntfy.sh/{topic}",
            data=message,
            headers={
                "Title": title,
                "Priority": "default",
                "Tags": "recycle",
                "Click": maps_link
            },
            timeout=10
        )
        
        if response.status_code != 200:
            st.error(f"ntfy returned status code: {response.status_code}")
            return False
            
        return True
        
    except Exception as e:
        st.error(f"Exception: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return False

# =============== Intent Parser ===============
def parse_intent(user_input: str) -> Dict[str, Any]:
    """Parse user intent and extract entities"""
    prompt = f"""Intent Classification Agent for Sustainable Living.

Classify intent and extract profile information.

**Intents:**
- "recycling" → waste, segregation, composting, e-waste, disposal
- "carbon_footprint" → travel emissions, fuel, environmental impact, CO2
- "energy_saving" → electricity, appliances, bills, energy consumption, power
- "unclear" → none match

**Extract if mentioned:**
- city, household_size, transport_mode, daily_travel_km
- electricity_usage (kWh), diet_type (veg/non-veg/mixed)
- waste_type (plastic/e-waste/organic/paper)

**JSON output only:**
{{
    "intent": "recycling",
    "entities": {{
        "city": "Mumbai",
        "waste_type": "plastic"
    }}
}}

User: "{user_input}"
"""
    
    try:
        response = st.session_state.llm.invoke(prompt)
        parsed = extract_json(response.content)
        
        if parsed:
            return {
                "intent": parsed.get("intent", "unclear"),
                "entities": parsed.get("entities", {})
            }
        else:
            return {"intent": "unclear", "entities": {}}
    except Exception as e:
        return {"intent": "unclear", "entities": {}, "error": str(e)}

# =============== Agent Functions ===============
def recycling_agent(user_input: str, entities: Dict[str, Any]) -> Dict[str, Any]:
    """Handle recycling queries - returns dict with text and location data"""
    city = entities.get("city", "your city")
    waste_type = entities.get("waste_type", "general waste")
    
    prompt = f"""Recycling Expert for Indian cities.

Context:
- Query: "{user_input}"
- City: {city}
- Waste: {waste_type}

JSON response:
{{
  "recycling_tips": "2-3 sentences on proper recycling",
  "services": ["Service 1", "Service 2", "Service 3"],
  "extra_tip": "One eco-friendly tip"
}}
"""
    
    try:
        response = st.session_state.llm.invoke(prompt)
        parsed = extract_json(response.content)
        
        if not parsed:
            parsed = {
                "recycling_tips": f"Separate and clean {waste_type} before recycling.",
                "services": [f"{city} Municipal Corporation", "Kabadiwalla Connect app"],
                "extra_tip": "Reduce single-use items."
            }
        
        # Get location data
        coords = geocode_location(city) if city.lower() not in ["your city", "unknown", ""] else None
        nearby_centers = []
        
        if coords:
            nearby_centers = find_nearby_recycling_centers(coords["lat"], coords["lon"], city)
        
        return {
            "type": "recycling",
            "text": parsed,
            "coords": coords,
            "centers": nearby_centers,
            "city": city
        }
    except Exception as e:
        return {
            "type": "recycling",
            "text": {
                "recycling_tips": f"Error: {str(e)}",
                "services": [],
                "extra_tip": ""
            },
            "coords": None,
            "centers": [],
            "city": city
        }

def carbon_footprint_agent(user_input: str, entities: Dict[str, Any]) -> str:
    """Handle carbon footprint queries"""
    city = entities.get("city", "your city")
    daily_km = float(entities.get("daily_travel_km", 10))
    transport = entities.get("transport_mode", "car")
    electricity = float(entities.get("electricity_usage", 200))
    diet = entities.get("diet_type", "mixed")
    household = int(entities.get("household_size", 1))
    
    # Calculate emissions
    transport_factors = {
        "car": 0.16, "bike": 0.08, "auto": 0.09, "bus": 0.04,
        "metro": 0.02, "ev": 0.05, "bicycle": 0.0, "walk": 0.0
    }
    diet_emissions = {"veg": 50, "non-veg": 85, "mixed": 70, "vegan": 40}
    
    transport_co2 = round(daily_km * transport_factors.get(transport.lower(), 0.12) * 26, 2)
    energy_co2 = round(electricity * 0.82, 2)
    diet_co2 = round(diet_emissions.get(diet.lower(), 70) * household, 2)
    
    total_monthly = transport_co2 + energy_co2 + diet_co2
    total_yearly = total_monthly * 12
    
    prompt = f"""Carbon Footprint Expert for India.

Profile: {city}, {daily_km} km/day via {transport}, {electricity} kWh/month, {diet} diet, {household} people

Calculated: Transport {transport_co2}, Energy {energy_co2}, Diet {diet_co2} kg CO₂/month
Total: {total_monthly} kg CO₂/month ({total_yearly} kg/year)

JSON: comparison (vs 1,900 kg/year avg), reduction_tips (5 tips), potential_savings
"""
    
    try:
        response = st.session_state.llm.invoke(prompt)
        parsed = extract_json(response.content)
        
        if not parsed:
            parsed = {
                "comparison": "Average Indian emits ~1,900 kg CO₂/year",
                "reduction_tips": [
                    "Use public transport or carpool",
                    "Switch to LED bulbs",
                    "Reduce meat consumption",
                    "Unplug unused devices",
                    "Plant trees"
                ],
                "potential_savings": int(total_monthly * 0.3)
            }
        
        result = f"### 🌍 Carbon Footprint Analysis\n\n"
        result += f"**📊 Monthly Breakdown:**\n"
        result += f"- 🚗 Transport: {transport_co2} kg CO₂\n"
        result += f"- ⚡ Energy: {energy_co2} kg CO₂\n"
        result += f"- 🍽️ Diet: {diet_co2} kg CO₂\n"
        result += f"- **Total: {total_monthly} kg CO₂/month ({total_yearly} kg CO₂/year)**\n\n"
        
        result += f"**📈 Comparison:**\n{parsed['comparison']}\n\n"
        
        result += "**💡 Reduction Strategies:**\n"
        for i, tip in enumerate(parsed['reduction_tips'], 1):
            result += f"{i}. {tip}\n"
        
        result += f"\n**💰 Potential Impact:** ~{parsed['potential_savings']} kg CO₂/month savings!"
        
        return result
    except Exception as e:
        return f"❌ Error calculating carbon footprint: {str(e)}"

def energy_saving_agent(user_input: str, entities: Dict[str, Any]) -> str:
    """Handle energy saving queries"""
    city = entities.get("city", "your city")
    electricity = float(entities.get("electricity_usage", 250))
    household = int(entities.get("household_size", 1))
    
    rate = get_electricity_rate(city)
    current_bill = round(electricity * rate, 2)
    benchmark = get_benchmark(household, electricity)
    
    # Breakdown
    if household <= 2:
        breakdown = {"cooling": 0.35, "heating": 0.20, "lighting": 0.15, 
                    "appliances": 0.25, "other": 0.05}
    else:
        breakdown = {"cooling": 0.40, "heating": 0.18, "lighting": 0.12,
                    "appliances": 0.25, "other": 0.05}
    
    breakdown_kwh = {k: round(electricity * v, 1) for k, v in breakdown.items()}
    
    prompt = f"""Energy Expert for India.

{city}, {electricity} kWh/month, {household} people, ₹{current_bill}/month
{benchmark}

JSON:
{{
    "tips": [
        "Switch to LED bulbs → Save ₹150-200/month",
        "Use AC at 24-25°C → Save ₹300-400/month",
        "Unplug devices → Save ₹100/month",
        "Use ceiling fans with AC → Save ₹200/month",
        "Service AC regularly → Save ₹150/month"
    ],
    "total_savings_kwh": 75,
    "total_savings_inr": 500
}}
"""
    
    try:
        response = st.session_state.llm.invoke(prompt)
        parsed = extract_json(response.content)
        
        if not parsed:
            parsed = {
                "tips": [
                    "Replace incandescent with LED bulbs",
                    "Optimize AC temperature settings",
                    "Unplug unused devices",
                    "Use natural light during daytime",
                    "Regular appliance maintenance"
                ],
                "total_savings_kwh": int(electricity * 0.25),
                "total_savings_inr": int(current_bill * 0.3)
            }
        
        result = f"### ⚡ Energy Saving Analysis\n\n"
        result += f"**📊 Current Usage:**\n"
        result += f"- Consumption: {electricity} kWh/month\n"
        result += f"- Current Bill: ₹{current_bill}/month\n"
        result += f"- Rate: ₹{rate}/kWh\n\n"
        
        result += f"**📈 Benchmark:** {benchmark}\n\n"
        
        result += "**🔌 Usage Breakdown:**\n"
        for category, kwh in breakdown_kwh.items():
            percentage = (kwh / electricity) * 100
            result += f"- {category.title()}: {kwh} kWh ({percentage:.0f}%)\n"
        
        result += "\n**💡 Energy Saving Recommendations:**\n"
        for i, tip in enumerate(parsed['tips'], 1):
            result += f"{i}. {tip}\n"
        
        result += f"\n**💰 Potential Savings:**\n"
        result += f"- Energy: {parsed['total_savings_kwh']} kWh/month "
        result += f"({parsed['total_savings_kwh']/electricity*100:.0f}% reduction)\n"
        result += f"- Cost: ₹{parsed['total_savings_inr']}/month\n"
        result += f"- Annual: ₹{parsed['total_savings_inr'] * 12}/year"
        
        return result
    except Exception as e:
        return f"❌ Error processing energy query: {str(e)}"

def handle_unclear_intent(user_input: str) -> str:
    """Handle unclear intents"""
    return """### ❓ I'm not sure what you're asking about

I can help you with:
- **♻️ Recycling & Waste Management** - Find recycling centers and proper disposal methods
- **🌍 Carbon Footprint** - Calculate and reduce your environmental impact
- **⚡ Energy Saving** - Get tips to reduce electricity bills

Try asking something like:
- "How do I recycle e-waste in Bangalore?"
- "Calculate my carbon footprint - I drive 30km daily"
- "How can I reduce my electricity bill?"
"""

# =============== Display Functions ===============
def display_recycling_response(data: Dict[str, Any]):
    """Display recycling response with map"""
    text_data = data["text"]
    coords = data["coords"]
    centers = data["centers"]
    city = data.get("city", "your area")
    
    st.markdown("### ♻️ Recycling & Waste Management")
    
    st.markdown(f"**📝 Recycling Tips:**")
    st.info(text_data["recycling_tips"])
    
    st.markdown("**🏢 Services & Resources:**")
    for service in text_data["services"]:
        st.markdown(f"- {service}")
    
    # Display centers and map
    if centers and len(centers) > 0:
        st.markdown("---")
        st.markdown(f"### 📍 Found {len(centers)} Nearby Recycling Centers")
        
        # Auto-send notification for the nearest center
        center_id = str(centers[0])
        if center_id not in st.session_state.notification_sent:
            with st.spinner("📱 Sending location to your phone..."):
                if send_ntfy_notification(st.session_state.ntfy_topic, centers[0], city):
                    st.success("✅ Notification sent to your phone!")
                    st.session_state.notification_sent.add(center_id)
                else:
                    st.warning("⚠️ Could not send notification")
        
        # Display locations in cards
        for idx, center in enumerate(centers[:5], 1):
            st.markdown(f"""
            <div class="location-card">
                <div class="location-name">📍 {center['name']}</div>
                <div style="margin-top: 0.5rem;">
                    <strong>Address:</strong> {center['address']}<br>
                    <strong>Distance:</strong> <span class="location-distance">{center['distance_km']} km away</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Display interactive map
        if coords:
            st.markdown("---")
            st.markdown("### 🗺️ Interactive Map")
            map_obj = create_map(centers, coords["lat"], coords["lon"])
            st_folium(map_obj, width=700, height=500, returned_objects=[])
            
            # Add OpenStreetMap link
            osm_link = f"https://www.openstreetmap.org/?mlat={coords['lat']}&mlon={coords['lon']}&zoom=13"
            st.markdown(f"[🔗 Open in OpenStreetMap]({osm_link})")
    
    st.markdown("---")
    st.markdown(f"**💡 Eco Tip:** {text_data['extra_tip']}")

# =============== Process Query ===============
def process_query(user_input: str) -> Dict[str, Any]:
    """Process user query through the agent system"""
    # Parse intent
    with st.spinner("🔍 Understanding your query..."):
        intent_result = parse_intent(user_input)
    
    intent = intent_result["intent"]
    entities = intent_result["entities"]
    
    # Route to appropriate agent
    if intent == "recycling":
        with st.spinner("♻️ Finding recycling information..."):
            return recycling_agent(user_input, entities)
    elif intent == "carbon_footprint":
        with st.spinner("🌍 Calculating carbon footprint..."):
            return {"type": "text", "content": carbon_footprint_agent(user_input, entities)}
    elif intent == "energy_saving":
        with st.spinner("⚡ Analyzing energy usage..."):
            return {"type": "text", "content": energy_saving_agent(user_input, entities)}
    else:
        return {"type": "text", "content": handle_unclear_intent(user_input)}

# =============== Main UI ===============
def main():
    # Header
    st.markdown('<h1 class="main-header">🌿 Sustainable Living Advisor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Ask me anything about recycling, carbon footprint, or energy saving!</p>', 
                unsafe_allow_html=True)
    
    # Sidebar with examples
    with st.sidebar:
        st.header("💡 Example Queries")
        
        example_queries = [
            "♻️ How do I recycle e-waste in Bangalore?",
            "♻️ Where can I dispose plastic waste in Mumbai?",
            "♻️ Find recycling centers near me in Delhi",
            "🌍 Calculate my carbon footprint - I drive 30km daily in a car",
            "🌍 What's the environmental impact of my diesel bike?",
            "⚡ How can I reduce electricity bill for a family of 4?",
            "⚡ Tips to save energy in Delhi summer"
        ]
        
        st.markdown("Click any example to try it:")
        for example in example_queries:
            if st.button(example, key=example, use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": example})
                response = process_query(example)
                st.session_state.messages.append({"role": "assistant", "content": response})
                st.rerun()
        
        st.markdown("---")
        
        # ntfy configuration section
        st.markdown("### 📱 Phone Notifications")
        st.markdown("Get location alerts on your phone!")
        
        with st.expander("⚙️ Setup ntfy"):
            st.markdown("""
            **Steps to setup:**
            1. Install **ntfy** app on your phone:
               - [Android](https://play.google.com/store/apps/details?id=io.heckel.ntfy)
               - [iOS](https://apps.apple.com/app/ntfy/id1625396347)
            2. Open the app and tap **+** to subscribe
            3. Enter a **unique topic name** (e.g., `recycling-alerts-john123`)
            4. Enter the same topic below
            
            **Privacy Note:** Use a unique random topic name to keep notifications private!
            """)
        
        ntfy_topic = st.text_input(
            "ntfy Topic:",
            value=st.session_state.ntfy_topic,
            placeholder="e.g., my-recycling-alerts-xyz",
            help="Your unique ntfy topic name"
        )
        
        if ntfy_topic != st.session_state.ntfy_topic:
            st.session_state.ntfy_topic = ntfy_topic
        
        if st.session_state.ntfy_topic:
            st.success(f"✅ Notifications enabled for: `{st.session_state.ntfy_topic}`")
            
            # Test notification button
            if st.button("🧪 Send Test Notification", use_container_width=True):
                try:
                    response = req.post(
                        f"https://ntfy.sh/{st.session_state.ntfy_topic}",
                        data="Test notification from Sustainable Living Advisor! 🌿".encode('utf-8'),
                        headers={
                            "Title": "Test Notification",
                            "Tags": "white_check_mark",
                            "Priority": "default"
                        },
                        timeout=10
                    )
                    if response.status_code == 200:
                        st.success("✅ Test notification sent! Check your phone.")
                    else:
                        st.error("❌ Failed to send test notification")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        else:
            st.info("ℹ️ Enter a topic name to enable notifications")
        
        st.markdown("---")
        st.markdown("### 🎯 Features")
        st.markdown("""
        - ♻️ **Recycling Centers** with interactive map
        - 🗺️ **Location Display** with real coordinates
        - 📱 **Phone Notifications** via ntfy
        - 🌍 **Carbon Calculations** from travel & energy
        - ⚡ **Energy Analysis** with cost savings
        - 🤖 **Automatic Routing** to right agent
        """)
        
        st.markdown("---")
        st.markdown("### 📦 Requirements")
        st.markdown("""
        ```bash
        pip install streamlit
        pip install folium
        pip install streamlit-folium
        pip install langchain-google-genai
        pip install python-dotenv
        pip install requests
        ```
        """)
        
        st.markdown("---")
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    
    # Chat interface
    chat_container = st.container()
    
    # Display chat history
    with chat_container:
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(f"""
                <div class="chat-message user-message">
                    <strong>You:</strong><br>{message["content"]}
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="chat-message assistant-message">
                    <strong>🌿 Assistant:</strong>
                </div>
                """, unsafe_allow_html=True)
                
                # Handle different response types
                response_data = message["content"]
                if isinstance(response_data, dict):
                    if response_data["type"] == "recycling":
                        display_recycling_response(response_data)
                    else:
                        st.markdown(response_data.get("content", ""))
                else:
                    st.markdown(response_data)
    
    # Input area
    st.markdown("---")
    col1, col2 = st.columns([5, 1])
    
    with col1:
        user_input = st.text_input(
            "Your question:",
            placeholder="Ask about recycling, carbon footprint, or energy saving...",
            key="user_input",
            label_visibility="collapsed"
        )
    
    with col2:
        send_button = st.button("Send", type="primary", use_container_width=True)
    
    # Process input
    if send_button and user_input:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        # Get response
        response = process_query(user_input)
        
        # Add assistant message
        st.session_state.messages.append({"role": "assistant", "content": response})
        
        # Rerun to show new messages
        st.rerun()
    
    # Welcome message if no chat history
    if len(st.session_state.messages) == 0:
        st.markdown("""
        <div style="text-align: center; padding: 3rem; color: #666;">
            <h3>👋 Welcome! How can I help you today?</h3>
            <p>Ask me about recycling, carbon footprint, or energy saving.</p>
            <p>Try clicking an example from the sidebar to get started!</p>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()