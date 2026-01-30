# ml-service/scripts/local_rag_service.py

from flask import Flask, request, jsonify
from flask_cors import CORS
import chromadb
# from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
from pathlib import Path
import json
import re

app = Flask(__name__)
CORS(app)

class LocalRAGAssistant:
    def __init__(self):
        print("🔄 Initializing Local RAG Assistant...")
        
        models_dir = Path(__file__).parent.parent / 'local_models'
        
        # 1. Load Embedding Model
        print("📥 Loading embedding model...")
        embedding_path = models_dir / 'embedding_model'
        if embedding_path.exists():
            self.embedding_model = SentenceTransformer(str(embedding_path))
        else:
            print("⚠️  Local embedding model not found, downloading...")
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Embedding model loaded")
        
        # 2. Load Text Generation Model
        print("📥 Loading text generation model...")
        gen_model_path = models_dir / 'text_generation'
        
        try:
            if gen_model_path.exists():
                self.tokenizer = AutoTokenizer.from_pretrained(str(gen_model_path))
                self.gen_model = AutoModelForCausalLM.from_pretrained(
                    str(gen_model_path),
                    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    device_map="auto" if torch.cuda.is_available() else None,
                    low_cpu_mem_usage=True
                )
            else:
                print("⚠️  Local generation model not found, downloading TinyLlama...")
                model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.gen_model = AutoModelForCausalLM.from_pretrained(model_name)
            
            # Create pipeline
            self.generator = pipeline(
                "text-generation",
                model=self.gen_model,
                tokenizer=self.tokenizer,
                max_length=512,
                temperature=0.7,
                do_sample=True,
                top_p=0.9
            )
            print("✅ Text generation model loaded")
            
        except Exception as e:
            print(f"⚠️  Could not load generation model: {e}")
            self.generator = None
        
        #3. Load Vector Store (NEW CHROMA API)
        print("📥 Loading vector store...")

        import os

        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        VECTOR_DIR = os.path.join(BASE_DIR, "..", "models", "vector_store")

        # Make sure directory exists
        os.makedirs(VECTOR_DIR, exist_ok=True)

        try:
            self.client = chromadb.PersistentClient(path=VECTOR_DIR)



            self.collection = self.client.get_collection(
                  name="hostel_issues"
                )


            print("✅ Vector store loaded from:", VECTOR_DIR)

        except Exception as e:
            print(f"❌ Vector store load failed: {e}")
            self.collection = None

        
        try:
            self.collection = self.client.get_collection(name="hostel_issues")
            print("✅ Vector store loaded")
        except:
            print("⚠️  Vector store not found! Run build_vector_store.py first")
            self.collection = None
        
        print("✅ Local RAG Assistant ready!\n")
    
    def retrieve_similar_issues(self, query, n_results=3):
        """Retrieve similar past issues using local embeddings"""
        
        if not self.collection:
            return []
        
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results
        )
        
        similar_issues = []
        for metadata, distance in zip(results['metadatas'][0], results['distances'][0]):
            # Change the score calculation to be more robust
            score = max(0, 100 * (1 - distance)) 
            similar_issues.append({
                **metadata,
                'similarity_score': f"{score:.1f}%"
            })
        
        return similar_issues
    
    def generate_solution_local(self, issue_description, category, priority, similar_issues):
        """Generate solution using LOCAL LLM (no API)"""
        
        # Build context from similar issues
        context = "Past similar issues and their solutions:\n\n"
        for i, issue in enumerate(similar_issues[:2], 1):  # Use top 2 for context
            context += f"{i}. Issue: {issue['title']}\n"
            context += f"   Solution: {issue['solution']}\n"
            context += f"   Time: {issue['resolution_time']} hours | Staff: {issue['staff']}\n\n"
        
        # Create prompt for local LLM
        prompt = f"""<|system|>
You are a hostel maintenance assistant. Provide a concise, practical solution.
</s>
<|user|>
Current Issue:
- Description: {issue_description}
- Category: {category}
- Priority: {priority}

{context}

Based on the similar past issues above, provide:
1. Immediate action to take
2. Step-by-step solution
3. Estimated time to resolve
4. Staff needed

Keep response under 200 words, be direct and actionable.
</s>
<|assistant|>
"""
        
        try:
            if self.generator:
                # Generate with local LLM
                response = self.generator(
                    prompt,
                    max_new_tokens=250,
                    num_return_sequences=1,
                    pad_token_id=self.tokenizer.eos_token_id,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9
                )
                
                generated_text = response[0]['generated_text']
                
                # Extract only the assistant's response
                solution = generated_text.split("<|assistant|>")[-1].strip()

                solution = re.split(r'Based on the past similar issues', solution, flags=re.IGNORECASE)[0].strip()
                
                return {
                    'success': True,
                    'solution': solution,
                    'method': 'local_llm',
                    'similar_issues_used': len(similar_issues)
                }
            else:
                # Fallback to template-based solution
                return self._generate_template_solution(similar_issues, category, priority)
        
        except Exception as e:
            print(f"⚠️  Local generation error: {e}")
            return self._generate_template_solution(similar_issues, category, priority)
    
    def _generate_template_solution(self, similar_issues, category, priority):
        """Fallback: Generate structured solution from templates"""
        
        if not similar_issues:
            return {
                'success': True,
                'solution': self._get_generic_solution(category, priority),
                'method': 'template_generic',
                'similar_issues_used': 0
            }
        
        best_match = similar_issues[0]
        
        solution = f"""**Recommended Solution** (Based on {best_match.get('similar_count', 1)} similar cases)

**Immediate Action:**
Contact {best_match['staff']} immediately.

**Solution Steps:**
{best_match['solution']}

**Estimated Time:** {best_match['resolution_time']} hours
**Priority:** {priority}

**Success Rate:** This solution has worked in {best_match.get('similar_count', 1)} similar cases with {best_match['similarity_score']*100:.0f}% match.
"""
        
        return {
            'success': True,
            'solution': solution,
            'method': 'template_similar',
            'similar_issues_used': len(similar_issues)
        }
    
    def _get_generic_solution(self, category, priority):
        """Generic solutions by category when no similar issues found"""
        
        solutions = {
            'PLUMBING': """**Immediate Action:**
1. Turn off water supply to affected area if leaking
2. Contact hostel plumber immediately
3. Document the issue with photos

**Common Solutions:**
- Leaking tap: Replace washer or tap assembly
- Clogged drain: Use plunger or drain cleaner
- Low water pressure: Check main valve and filters

**Estimated Time:** 1-3 hours
**Staff Needed:** Plumber""",

            'ELECTRICAL': """**Immediate Action:**
1. SAFETY FIRST: Turn off power if sparking or burning smell
2. Do not touch wet electrical equipment
3. Contact electrician immediately

**Common Solutions:**
- Power socket issue: Check circuit breaker, replace socket
- Light not working: Replace bulb or tube light
- Flickering: Check loose connections

**Estimated Time:** 0.5-2 hours
**Staff Needed:** Electrician""",

            'INTERNET': """**Immediate Action:**
1. Restart your device (phone/laptop)
2. Forget and reconnect to WiFi
3. Check if others have same issue

**Common Solutions:**
- No connection: Restart router
- Slow speed: Check bandwidth usage, reposition router
- Frequent disconnection: Change WiFi channel

**Estimated Time:** 1-3 hours
**Staff Needed:** IT Support""",

            'CLEANLINESS': """**Immediate Action:**
1. Report to hostel warden
2. Take photos for documentation
3. Avoid affected area if health hazard

**Common Solutions:**
- Pest control: Apply gel/spray, seal entry points
- Garbage: Schedule immediate collection
- Deep cleaning: Arrange professional cleaning

**Estimated Time:** 2-4 hours
**Staff Needed:** Cleaning staff / Pest control""",

            'FURNITURE': """**Immediate Action:**
1. Do not use damaged furniture (safety risk)
2. Mark the item clearly
3. Report to maintenance

**Common Solutions:**
- Broken bed/chair: Repair or replace damaged parts
- Stuck drawer: Lubricate or adjust alignment
- Loose screws: Tighten all fittings

**Estimated Time:** 2-4 hours
**Staff Needed:** Carpenter / Maintenance staff""",
        }
        
        return solutions.get(category, """**Immediate Action:**
Contact hostel management and describe the issue in detail.

**Next Steps:**
1. Document the problem (photos/video)
2. Get a complaint reference number
3. Follow up after 24 hours if not resolved

**Estimated Time:** Varies by issue
**Staff Needed:** To be determined by management""")

# Initialize RAG Assistant
print("=" * 60)
print("🤖 INITIALIZING LOCAL RAG ASSISTANT")
print("=" * 60 + "\n")

try:
    rag_assistant = LocalRAGAssistant()
except Exception as e:
    print(f"❌ Failed to initialize: {e}")
    rag_assistant = None

# ============= API ENDPOINTS =============

@app.route('/health', methods=['GET'])
def health():
    """Health check"""
    has_generator = rag_assistant.generator is not None if rag_assistant else False
    has_vector_store = rag_assistant.collection is not None if rag_assistant else False
    
    return jsonify({
        'status': 'healthy',
        'service': 'Local RAG Solution Assistant',
        'version': '2.0.0 (Fully Local)',
        'dependencies': {
            'embedding_model': 'loaded' if rag_assistant else 'failed',
            'generation_model': 'loaded' if has_generator else 'template_mode',
            'vector_store': 'loaded' if has_vector_store else 'not_found'
        },
        'mode': 'local_llm' if has_generator else 'template_based'
    })

@app.route('/suggest_solution', methods=['POST'])
def suggest_solution():
    """Main RAG endpoint - suggest solution for new issue"""
    try:
        if not rag_assistant:
            return jsonify({
                'success': False,
                'error': 'RAG assistant not initialized'
            }), 500
        
        data = request.json
        
        if not data or 'description' not in data:
            return jsonify({
                'success': False,
                'error': 'Description is required'
            }), 400
        
        description = data['description']
        category = data.get('category', 'OTHER')
        priority = data.get('priority', 'MEDIUM')
        
        # Retrieve similar issues (local embedding search)
        similar_issues = rag_assistant.retrieve_similar_issues(
            query=f"{description} {category}",
            n_results=3
        )
        
        # Generate solution (local LLM or template)
        solution_result = rag_assistant.generate_solution_local(
            issue_description=description,
            category=category,
            priority=priority,
            similar_issues=similar_issues
        )
        
        return jsonify({
            'success': True,
            'data': {
                **solution_result,
                'similar_issues': similar_issues,
                'retrieval_count': len(similar_issues)
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/search_solutions', methods=['POST'])
def search_solutions():
    """Search past solutions without generation"""
    try:
        if not rag_assistant:
            return jsonify({
                'success': False,
                'error': 'RAG assistant not initialized'
            }), 500
        
        data = request.json
        
        if not data or 'query' not in data:
            return jsonify({
                'success': False,
                'error': 'Query is required'
            }), 400
        
        query = data['query']
        n_results = data.get('n_results', 5)
        
        similar_issues = rag_assistant.retrieve_similar_issues(query, n_results)
        
        return jsonify({
            'success': True,
            'data': {
                'results': similar_issues,
                'count': len(similar_issues)
            }
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/add_solution', methods=['POST'])
def add_solution():
    """Add new resolved issue to vector store"""
    try:
        if not rag_assistant or not rag_assistant.collection:
            return jsonify({
                'success': False,
                'error': 'Vector store not available'
            }), 500
        
        data = request.json
        
        required_fields = ['id', 'title', 'description', 'category', 'solution', 'staff']
        if not all(field in data for field in required_fields):
            return jsonify({
                'success': False,
                'error': f'Required fields: {required_fields}'
            }), 400
        
        # Prepare document
        doc_text = f"""
        Title: {data['title']}
        Description: {data['description']}
        Category: {data['category']}
        Priority: {data.get('priority', 'MEDIUM')}
        Solution: {data['solution']}
        Staff: {data['staff']}
        Equipment: {data.get('equipment', 'N/A')}
        """
        
        # Add to collection
        rag_assistant.collection.add(
            documents=[doc_text],
            metadatas=[{
                'title': data['title'],
                'category': data['category'],
                'priority': data.get('priority', 'MEDIUM'),
                'solution': data['solution'],
                'staff': data['staff'],
                'resolution_time': data.get('resolution_time', 0),
                'hostel': data.get('hostel', 'Unknown'),
                'similar_count': 1
            }],
            ids=[data['id']]
        )
        
        return jsonify({
            'success': True,
            'message': 'Solution added to local knowledge base'
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🚀 LOCAL RAG SOLUTION ASSISTANT SERVICE")
    print("=" * 60)
    print("\n📡 Server starting on http://localhost:5002")
    print("🔒 100% Local - No API keys needed!")
    print("\n🔗 Available endpoints:")
    print("  GET  /health")
    print("  POST /suggest_solution")
    print("  POST /search_solutions")
    print("  POST /add_solution")
    print("\n" + "=" * 60 + "\n")
    
    app.run(host='0.0.0.0', port=5002, debug=True)