from flask import Flask, jsonify

app = Flask(__name__)

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy'}), 200

@app.route('/api', methods=['GET'])
def index():
    return jsonify({'message': 'Mediscan API'}), 200

if __name__ == '__main__':
    app.run(debug=True, port=5000)
