from flask import Flask, render_template, request, redirect, url_for, session, Response, flash, jsonify
from functools import wraps
import cv2
from motion import MotionCamera
import os
import time

app = Flask(__name__, template_folder='templates')
app.secret_key = 'super-secret-key'

# Replace with a real user store for production
USER_STORE = {
    'admin': 'password123'
}

camera = MotionCamera(src=0)
recording = False
sensitivity = 1000

try:
    camera.start()
    print("Camera started successfully!")
except Exception as e:
    print(f'Camera start failed: {e}')


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'username' not in session:
            flash('Login required', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


@app.route('/')
def index():
    if 'username' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        if username in USER_STORE and USER_STORE[username] == password:
            session['username'] = username
            flash('Welcome, ' + username, 'success')
            return redirect(url_for('dashboard'))
        flash('Invalid credentials', 'danger')

    return render_template('login.html')


@app.route('/logout')
def logout():
    session.pop('username', None)
    flash('Logged out successfully', 'info')
    return redirect(url_for('login'))


@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html', username=session['username'])


@app.route('/api/camera/status')
@login_required
def camera_status():
    return jsonify({
        'status': 'active' if camera.running else 'inactive',
        'recording': recording,
        'sensitivity': sensitivity,
        'detection_enabled': camera.detection_enabled,
        'model_loaded': False
    })


@app.route('/api/camera/toggle', methods=['POST'])
@login_required
def toggle_camera():
    if camera.running:
        camera.stop()
        status = 'stopped'
    else:
        try:
            camera.start()
            status = 'started'
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    return jsonify({'status': status})


@app.route('/api/detection/toggle', methods=['POST'])
@login_required
def toggle_detection():
    enabled = camera.toggle_detection()
    return jsonify({'detection_enabled': enabled})


@app.route('/api/recording/toggle', methods=['POST'])
@login_required
def toggle_recording():
    global recording
    recording = not recording
    return jsonify({'recording': recording})


@app.route('/api/sensitivity', methods=['POST'])
@login_required
def set_sensitivity():
    global sensitivity
    data = request.get_json()
    if 'value' in data:
        sensitivity = int(data['value'])
        camera.min_contour_area = sensitivity
    return jsonify({'sensitivity': sensitivity})


@app.route('/api/snapshot', methods=['POST'])
@login_required
def take_snapshot():
    frame = camera.get_frame()
    if frame is not None:
        # Create snapshots directory if it doesn't exist
        os.makedirs('snapshots', exist_ok=True)
        timestamp = int(time.time())
        filename = f'snapshots/snapshot_{timestamp}.jpg'
        cv2.imwrite(filename, frame)
        return jsonify({'success': True, 'filename': filename})
    return jsonify({'success': False, 'error': 'No frame available'})


def generate_frame():
    while True:
        frame = camera.get_frame()
        if frame is None:
            continue
        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@app.route('/video_feed')
@login_required
def video_feed():
    return Response(generate_frame(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/shutdown')
def shutdown():
    camera.stop()
    func = request.environ.get('werkzeug.server.shutdown')
    if func is not None:
        func()
    return 'Server shutting down...'


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
