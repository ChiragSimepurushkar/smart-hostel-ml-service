# ml-service/scripts/test_api.py
import requests
import json

BASE_URL = "http://localhost:5001"

def test_health():
    """Test health endpoint"""
    print("🔍 Testing /health endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(json.dumps(response.json(), indent=2))
    print()

def test_category():
    """Test category prediction"""
    print("🔍 Testing /predict/category endpoint...")
    
    test_cases = [
        "water leaking from bathroom tap",
        "wifi not connecting in my room",
        "food quality is very bad today",
        "light bulb needs replacement",
        "cockroaches everywhere need pest control"
    ]
    
    for description in test_cases:
        response = requests.post(
            f"{BASE_URL}/predict/category",
            json={"description": description}
        )
        
        if response.status_code == 200:
            data = response.json()['data']
            print(f"Input: {description}")
            print(f"Category: {data['category']} ({data['confidence']:.2f} confidence)")
            print()
        else:
            print(f"Error: {response.status_code}")
            print(response.text)
            print()

def test_priority():
    """Test priority prediction"""
    print("🔍 Testing /predict/priority endpoint...")
    
    test_cases = [
        "water leaking please fix soon",
        "emergency gas leak need help immediately",
        "wifi slow need restart",
        "dangerous electrical short circuit sparking"
    ]
    
    for description in test_cases:
        response = requests.post(
            f"{BASE_URL}/predict/priority",
            json={"description": description}
        )
        
        if response.status_code == 200:
            data = response.json()['data']
            print(f"Input: {description}")
            print(f"Priority: {data['priority']} ({data['confidence']:.2f} confidence)")
            print()
        else:
            print(f"Error: {response.status_code}")
            print()

def test_combined():
    """Test combined prediction"""
    print("🔍 Testing /predict/combined endpoint...")
    
    test_cases = [
        "emergency water flooding in room help immediately",
        "wifi password not working cannot connect",
        "cockroaches in room need pest control urgent",
        "electrical short circuit sparking dangerous"
    ]
    
    for description in test_cases:
        response = requests.post(
            f"{BASE_URL}/predict/combined",
            json={"description": description}
        )
        
        if response.status_code == 200:
            data = response.json()['data']
            print(f"Input: {description}")
            print(f"Category: {data['category']} ({data['category_confidence']:.2f})")
            print(f"Priority: {data['priority']} ({data['priority_confidence']:.2f})")
            print()
        else:
            print(f"Error: {response.status_code}")
            print()

def test_similar():
    """Test find similar issues"""
    print("🔍 Testing /find_similar endpoint...")
    
    existing_issues = [
        {"id": "1", "title": "Water tap broken", "description": "bathroom tap not working need fix"},
        {"id": "2", "title": "WiFi issue", "description": "internet connection very slow"},
        {"id": "3", "title": "Food problem", "description": "mess food quality poor"},
    ]
    
    new_description = "tap in bathroom leaking water everywhere"
    
    response = requests.post(
        f"{BASE_URL}/find_similar",
        json={
            "description": new_description,
            "existing_issues": existing_issues
        }
    )
    
    if response.status_code == 200:
        data = response.json()['data']
        print(f"New Issue: {new_description}")
        print(f"Similar Issues Found: {len(data['similar_issues'])}")
        
        for similar in data['similar_issues']:
            print(f"  - {similar['title']} (similarity: {similar['similarity_score']:.2f})")
        print()
    else:
        print(f"Error: {response.status_code}")
        print()

if __name__ == "__main__":
    print("=" * 60)
    print("🧪 ML SERVICE API TESTS")
    print("=" * 60)
    print()
    
    try:
        test_health()
        test_category()
        test_priority()
        test_combined()
        test_similar()
        
        print("=" * 60)
        print("✅ ALL TESTS COMPLETED!")
        print("=" * 60)
    
    except requests.exceptions.ConnectionError:
        print("❌ Error: Cannot connect to ML service")
        print("Make sure the ML service is running:")
        print("  python scripts/ml_service.py")