from flask import Flask, render_template, request, jsonify
from plagiarism_detector import PlagiarismDetector

app = Flask(__name__)
detector = PlagiarismDetector(enable_transformer=False)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/check', methods=['POST'])
def check_plagiarism():
    try:
        text1 = request.form.get('text1', '')
        text2 = request.form.get('text2', '')

        if not text1 or not text2:
            return jsonify({'error': 'Please provide both texts.'}), 400

        result = detector.detect_single_pair(text1, text2)
        sim = result['similarity_breakdown']

        return jsonify({
            'is_plagiarized': result['is_plagiarized'],
            'confidence': f"{result['confidence']*100:.2f}%",
            'tfidf': f"{sim['tfidf_cosine']*100:.2f}%",
            'jaccard': f"{sim['char_jaccard']*100:.2f}%",
            'transformer': f"{sim['transformer_similarity']*100:.2f}%",
            'message': result['message']
        })

    except Exception as e:
        return jsonify({'error': f"Server error: {str(e)}"}), 500


if __name__ == '__main__':
    app.run(debug=True)
