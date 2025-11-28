import json
import click
from agent.graph_hybrid import build_graph


@click.command()
@click.option('--batch', required=True, help='Path to input JSONL file with questions')
@click.option('--out', required=True, help='Path to output JSONL file for results')
def main(batch, out):
    """
    Run the hybrid agent on a batch of questions from JSONL file.
    Outputs results in the required format to output JSONL.
    """
    print(f"Loading questions from: {batch}")
    print(f"Output will be written to: {out}")
    print("="*60)
    
    # Load questions
    questions = []
    with open(batch, 'r') as f:
        for line in f:
            questions.append(json.loads(line.strip()))
    
    print(f"Loaded {len(questions)} questions\n")
    
    # Build graph
    graph = build_graph()
    
    # Process each question
    results = []
    for i, q in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] Processing: {q['id']}")
        print(f"Question: {q['question'][:80]}...")
        
        # Invoke graph
        state = {
            'question': q['question'],
            'format_hint': q.get('format_hint', '')
        }
        
        try:
            result = graph.invoke(state)
            final = result.get('final_answer', {})
            
            # Format output according to contract
            output = {
                'id': q['id'],
                'final_answer': final.get('final_answer'),
                'sql': final.get('sql', ''),
                'confidence': final.get('confidence', 0.0),
                'explanation': final.get('explanation', ''),
                'citations': final.get('citations', [])
            }
            
            print(f"  Answer: {output['final_answer']}")
            print(f"  Confidence: {output['confidence']}")
            
            results.append(output)
            
        except Exception as e:
            print(f"  ERROR: {str(e)}")
            # Add error result
            results.append({
                'id': q['id'],
                'final_answer': None,
                'sql': '',
                'confidence': 0.0,
                'explanation': f"Error: {str(e)}",
                'citations': []
            })
    
    # Write results
    print(f"\n{'='*60}")
    print(f"Writing {len(results)} results to {out}")
    
    with open(out, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')
    
    print("Done!")
    print("="*60)


if __name__ == '__main__':
    main()
