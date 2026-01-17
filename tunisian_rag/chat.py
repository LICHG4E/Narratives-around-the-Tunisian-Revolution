"""
Simple Chat Interface for the Tunisian Revolution RAG System
Run this file to start chatting with the model!
"""

import sys
import os
from pathlib import Path

# Make sure we're in the right directory
script_dir = Path(__file__).parent.absolute()
os.chdir(script_dir)
sys.path.insert(0, str(script_dir))

from src.pipeline.rag_pipeline import RAGPipeline


def main():
    print("\n" + "="*50)
    print("  Tunisian Revolution Q&A System")
    print("  Type your question and press Enter")
    print("  Type 'quit' to exit")
    print("="*50 + "\n")
    
    # Initialize the system
    print("Loading the model... (this may take a few seconds)")
    
    try:
        pipeline = RAGPipeline(use_mock_llm=False)  # Use real LLM (LM Studio)
        print("Ready!\n")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Make sure you ran: python scripts/build_vector_db.py")
        return
    
    # Chat loop
    while True:
        try:
            question = input("You: ").strip()
            
            if not question:
                continue
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            # Get answer
            response = pipeline.process_query(question)
            
            # Clean up the answer for display
            answer = response.answer
            # Remove duplicate content and clean up
            lines = answer.split('\n')
            seen = set()
            clean_lines = []
            for line in lines:
                line = line.strip()
                if line and line not in seen and len(line) > 10:
                    seen.add(line)
                    clean_lines.append(line)
            answer = ' '.join(clean_lines[:5])  # Limit to first 5 unique lines
            
            # Truncate if too long
            if len(answer) > 500:
                answer = answer[:500] + "..."
            
            print(f"\nBot: {answer}\n")
            
            # Show sources if found
            if response.sources:
                print(f"(Sources: {len(response.sources)} documents found)\n")
                
        except EOFError:
            print("\nGoodbye!")
            break
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()
