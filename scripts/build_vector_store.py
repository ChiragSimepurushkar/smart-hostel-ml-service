# ml-service/scripts/build_vector_store.py

import json
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from pathlib import Path
import pandas as pd

class VectorStoreBuilder:
    def __init__(self):
        # Initialize embedding model (uses local model, no API needed)
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
             path="./models/vector_store"
       )

        
        # Create collection
        self.collection = self.client.get_or_create_collection(
            name="hostel_issues",
            metadata={"description": "Historical hostel issues with solutions"}
        )
    
    def load_historical_data(self):
        """Load or generate historical issues with solutions"""
        
        # Sample historical issues with solutions
        historical_issues = [
            {
                "id": "issue_001",
                "title": "WiFi not working Block A",
                "description": "Internet connection completely down in Block A second floor",
                "category": "INTERNET",
                "priority": "HIGH",
                "solution": "Restarted main router in Block A. Cable connection was loose. Tightened ethernet cable and system restored.",
                "resolution_time_hours": 2.5,
                "staff_assigned": "Prakash Singh (IT Support)",
                "status": "RESOLVED",
                "similar_issues_count": 8,
                "hostel": "Block A",
                "equipment_used": ["Ethernet cable", "Router"],
                "preventive_action": "Schedule monthly router maintenance"
            },
            {
                "id": "issue_002",
                "title": "Water leaking bathroom tap",
                "description": "Bathroom tap continuously leaking water, floor always wet",
                "category": "PLUMBING",
                "priority": "MEDIUM",
                "solution": "Replaced worn-out washer in tap. Applied plumber's tape to prevent future leaks. Tested for 30 minutes.",
                "resolution_time_hours": 1.5,
                "staff_assigned": "Ramesh Kumar (Plumber)",
                "status": "RESOLVED",
                "similar_issues_count": 15,
                "hostel": "Block B",
                "equipment_used": ["Washer", "Plumber's tape", "Wrench"],
                "preventive_action": "Replace all tap washers quarterly"
            },
            {
                "id": "issue_003",
                "title": "Power socket not working",
                "description": "Room power socket sparking and not working, dangerous situation",
                "category": "ELECTRICAL",
                "priority": "EMERGENCY",
                "solution": "Immediately cut power to room. Found loose wire in socket. Replaced entire socket assembly. Checked all room sockets for similar issues.",
                "resolution_time_hours": 0.5,
                "staff_assigned": "Suresh Yadav (Electrician)",
                "status": "RESOLVED",
                "similar_issues_count": 3,
                "hostel": "Block A",
                "equipment_used": ["Socket assembly", "Wire stripper", "Multimeter"],
                "preventive_action": "Annual electrical safety inspection"
            },
            {
                "id": "issue_004",
                "title": "Cockroaches in room",
                "description": "Multiple cockroaches seen in room and cupboard, need pest control",
                "category": "CLEANLINESS",
                "priority": "MEDIUM",
                "solution": "Applied gel-based pesticide in corners and cracks. Sealed entry points. Advised student to keep food sealed. Follow-up spray scheduled after 1 week.",
                "resolution_time_hours": 3.0,
                "staff_assigned": "Deepak Verma (Cleaner)",
                "status": "RESOLVED",
                "similar_issues_count": 12,
                "hostel": "Block C",
                "equipment_used": ["Cockroach gel", "Spray", "Sealant"],
                "preventive_action": "Monthly preventive pest control for entire block"
            },
            {
                "id": "issue_005",
                "title": "Broken bed frame",
                "description": "Bed frame wood cracked, unsafe to sleep",
                "category": "FURNITURE",
                "priority": "HIGH",
                "solution": "Replaced broken wooden slat. Reinforced frame with metal brackets. Checked other beds in same batch for similar damage.",
                "resolution_time_hours": 4.0,
                "staff_assigned": "Vikram Sharma (Carpenter)",
                "status": "RESOLVED",
                "similar_issues_count": 5,
                "hostel": "Block B",
                "equipment_used": ["Wooden slat", "Metal brackets", "Screws", "Wood glue"],
                "preventive_action": "Inspect all beds from same batch"
            },
            {
                "id": "issue_006",
                "title": "AC not cooling",
                "description": "Air conditioner running but not cooling room, very hot",
                "category": "ELECTRICAL",
                "priority": "HIGH",
                "solution": "Cleaned AC filter which was heavily clogged with dust. Checked refrigerant levels - found adequate. Cleaned condenser coils. AC cooling properly after service.",
                "resolution_time_hours": 2.0,
                "staff_assigned": "Suresh Yadav (Electrician)",
                "status": "RESOLVED",
                "similar_issues_count": 20,
                "hostel": "Block A",
                "equipment_used": ["AC cleaning solution", "Coil cleaner", "Vacuum"],
                "preventive_action": "Clean AC filters every 2 months"
            },
            {
                "id": "issue_007",
                "title": "Door lock jammed",
                "description": "Room door lock stuck, key not turning, cannot lock room",
                "category": "FURNITURE",
                "priority": "HIGH",
                "solution": "Applied graphite lubricant to lock mechanism. Key was slightly bent - straightened it. Lock working smoothly now. Provided duplicate key.",
                "resolution_time_hours": 0.75,
                "staff_assigned": "Vikram Sharma (Maintenance)",
                "status": "RESOLVED",
                "similar_issues_count": 10,
                "hostel": "Block C",
                "equipment_used": ["Graphite lubricant", "Key duplicator"],
                "preventive_action": "Lubricate all locks quarterly"
            },
            {
                "id": "issue_008",
                "title": "Slow internet speed",
                "description": "WiFi connected but very slow speed, cannot attend online classes",
                "category": "INTERNET",
                "priority": "HIGH",
                "solution": "Router was handling too many connections. Split load by enabling second router in block. Optimized channel selection to avoid interference. Speed improved from 5 Mbps to 50 Mbps.",
                "resolution_time_hours": 3.5,
                "staff_assigned": "Prakash Singh (IT Support)",
                "status": "RESOLVED",
                "similar_issues_count": 18,
                "hostel": "Block B",
                "equipment_used": ["Additional router", "Ethernet cables", "WiFi analyzer"],
                "preventive_action": "Monitor bandwidth usage, upgrade plan if needed"
            }
        ]
        
        # Save to file
        data_dir = Path(__file__).parent.parent / 'data'
        data_dir.mkdir(exist_ok=True)
        
        with open(data_dir / 'historical_issues.json', 'w') as f:
            json.dump(historical_issues, f, indent=2)
        
        print(f"✅ Generated {len(historical_issues)} historical issues")
        return historical_issues
    
    def build_vector_store(self, issues):
        """Create embeddings and store in ChromaDB"""
        
        print("🔄 Building vector store...")
        
        # Prepare documents for embedding
        documents = []
        metadatas = []
        ids = []
        
        for issue in issues:
            # Combine title, description, and solution for better context
            doc_text = f"""
            Title: {issue['title']}
            Description: {issue['description']}
            Category: {issue['category']}
            Priority: {issue['priority']}
            Solution: {issue['solution']}
            Staff: {issue['staff_assigned']}
            Equipment Used: {', '.join(issue['equipment_used'])}
            """
            
            documents.append(doc_text)
            ids.append(issue['id'])
            
            # Store metadata
            metadatas.append({
                "title": issue['title'],
                "category": issue['category'],
                "priority": issue['priority'],
                "resolution_time": issue['resolution_time_hours'],
                "staff": issue['staff_assigned'],
                "solution": issue['solution'],
                "hostel": issue['hostel'],
                "similar_count": issue['similar_issues_count']
            })
        
        # Add to collection
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        print(f"✅ Added {len(documents)} documents to vector store")
        print(f"💾 Vector store saved to: ./models/vector_store")
    
    def test_retrieval(self):
        """Test the vector store with sample queries"""
        
        print("\n🧪 Testing retrieval...")
        
        test_queries = [
            "wifi not working in my room",
            "water leaking from tap",
            "cockroaches everywhere",
            "bed frame broken"
        ]
        
        for query in test_queries:
            print(f"\n Query: {query}")
            results = self.collection.query(
                query_texts=[query],
                n_results=2
            )
            
            print("📊 Top Results:")
            for i, (doc, metadata, distance) in enumerate(zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            )):
                print(f"\n  {i+1}. {metadata['title']}")
                print(f"     Category: {metadata['category']}")
                print(f"     Solution: {metadata['solution'][:100]}...")
                print(f"     Similarity Score: {1 - distance:.3f}")

def main():
    print("=" * 60)
    print("🔨 BUILDING VECTOR STORE FOR RAG")
    print("=" * 60 + "\n")
    
    builder = VectorStoreBuilder()
    
    # Load or generate historical data
    issues = builder.load_historical_data()
    
    # Build vector store
    builder.build_vector_store(issues)
    
    # Test retrieval
    builder.test_retrieval()
    
    print("\n" + "=" * 60)
    print("✅ VECTOR STORE BUILT SUCCESSFULLY!")
    print("=" * 60)

if __name__ == "__main__":
    main()