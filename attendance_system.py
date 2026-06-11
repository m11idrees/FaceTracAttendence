import cv2
import face_recognition
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import tkinter as tk
from tkinter import simpledialog, messagebox, scrolledtext, ttk
import datetime
import json
import gspread
from google.oauth2.service_account import Credentials
import numpy as np
import threading
from queue import Queue
import re
import platform

# ==================== ENVIRONMENT SETUP ====================
# Load .env file if python-dotenv is installed (optional dependency)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed; rely on system env vars

# ==================== CONFIGURATION ====================
# GOOGLE SHEETS SETUP
USE_GOOGLE_SHEETS = True  # Set to True to enable Google Sheets

# EMAIL CONFIG — loaded from .env file or environment variables
# See .env.example for the required variables
EMAIL_CONFIG = {
    'smtp_server': os.getenv('SMTP_SERVER', 'smtp.gmail.com'),
    'smtp_port': int(os.getenv('SMTP_PORT', '587')),
    'sender_email': os.getenv('SENDER_EMAIL', ''),
    'sender_password': os.getenv('SENDER_PASSWORD', '')
}

# PERFORMANCE TUNING
FACE_DETECT_SCALE = 0.25           # Downscale factor for face detection (0.25 = 4x smaller)
PROCESS_EVERY_N_FRAMES = 3         # Only run face detection on every Nth frame
FACE_MATCH_TOLERANCE = 0.6         # Lower = stricter matching
ATTENDANCE_TIMEOUT_SECONDS = 120   # Auto-stop attendance marking after this many seconds
CAMERA_TEST_SECONDS = 5            # Camera preview test duration

# ==================== UTILITIES ====================
def is_valid_email(email):
    """Validate email address format."""
    return bool(re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', email))

# ==================== FACE DATABASE ====================
class FaceDatabase:
    def __init__(self):
        self.students_file = "students.json"
        self.encodings_file = "face_encodings.json"
        self._cached_np_encodings = {}
        self._cache_dirty = True
        self.load_data()
    
    def load_data(self):
        try:
            with open(self.students_file, 'r') as f:
                self.students = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            self.students = {}
        
        try:
            with open(self.encodings_file, 'r') as f:
                self.face_encodings = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            self.face_encodings = {}
        
        self._cache_dirty = True
    
    def save_data(self):
        with open(self.students_file, 'w') as f:
            json.dump(self.students, f, indent=4)
        with open(self.encodings_file, 'w') as f:
            json.dump(self.face_encodings, f, indent=4)
    
    def add_student(self, uid, name, email, face_encoding):
        self.students[uid] = {'name': name, 'email': email}
        self.face_encodings[uid] = face_encoding
        self._cache_dirty = True
        self.save_data()
        print(f"Student {name} added successfully!")
    
    def get_all_students(self):
        return self.students
    
    def get_known_faces(self):
        """Return pre-computed numpy arrays for fast face comparison.
        Automatically skips orphan encodings that have no matching student record."""
        if self._cache_dirty:
            self._cached_np_encodings = {}
            for uid, enc in self.face_encodings.items():
                if uid in self.students:
                    self._cached_np_encodings[uid] = np.array(enc)
                else:
                    print(f"⚠️ Orphan encoding for UID {uid}, skipping")
            self._cache_dirty = False
        return self._cached_np_encodings

# ==================== EMAIL SERVICE ====================
class EmailService:
    def __init__(self, config):
        self.config = config
        self._queue = Queue()
        self._worker = threading.Thread(target=self._email_worker, daemon=True)
        self._worker.start()
    
    def _is_configured(self):
        """Check if email credentials are set."""
        return bool(self.config.get('sender_email') and self.config.get('sender_password'))
    
    def _email_worker(self):
        """Background worker that drains the email queue one-by-one."""
        while True:
            recipient_email, subject, message = self._queue.get()
            try:
                self._send_single(recipient_email, subject, message)
            except Exception as e:
                print(f"Failed to send email to {recipient_email}: {e}")
            finally:
                self._queue.task_done()
    
    def _send_single(self, recipient_email, subject, message):
        """Send one email (called from the worker thread)."""
        if not self._is_configured():
            print("⚠️ Email credentials not configured. Set SENDER_EMAIL and SENDER_PASSWORD in .env")
            return False
        
        msg = MIMEMultipart()
        msg['From'] = self.config['sender_email']
        msg['To'] = recipient_email
        msg['Subject'] = subject
        msg.attach(MIMEText(message, 'plain'))
        
        server = smtplib.SMTP(self.config['smtp_server'], self.config['smtp_port'])
        server.starttls()
        server.login(self.config['sender_email'], self.config['sender_password'])
        server.sendmail(self.config['sender_email'], recipient_email, msg.as_string())
        server.quit()
        print(f"Email sent to {recipient_email}")
        return True
    
    def send_email(self, recipient_email, subject, message):
        """Queue an email for async delivery (returns immediately)."""
        self._queue.put((recipient_email, subject, message))
    
    def send_batch(self, emails):
        """Send multiple emails over a single SMTP connection.
        emails: list of (recipient, subject, message) tuples.
        Returns the number of emails successfully sent."""
        if not self._is_configured():
            print("⚠️ Email credentials not configured. Skipping batch send.")
            return 0
        
        sent = 0
        try:
            server = smtplib.SMTP(self.config['smtp_server'], self.config['smtp_port'])
            server.starttls()
            server.login(self.config['sender_email'], self.config['sender_password'])
            
            for recipient, subject, message in emails:
                try:
                    msg = MIMEMultipart()
                    msg['From'] = self.config['sender_email']
                    msg['To'] = recipient
                    msg['Subject'] = subject
                    msg.attach(MIMEText(message, 'plain'))
                    server.sendmail(self.config['sender_email'], recipient, msg.as_string())
                    sent += 1
                    print(f"Email sent to {recipient}")
                except Exception as e:
                    print(f"Failed to send to {recipient}: {e}")
            
            server.quit()
        except Exception as e:
            print(f"SMTP connection error: {e}")
        
        return sent

# ==================== GOOGLE SHEETS SERVICE ====================
class GoogleSheetsService:
    def __init__(self):
        self.credentials_file = "credentials.json"
        self.sheet_name = "FaceTrack Attendance"
        self.sheet = None
        self.initialized = False
        self.log_callback = None       # Bug 3 fix: initialize to None
        self._pending_rows = []        # Perf 6: buffer rows for batch write
        self._batch_lock = threading.Lock()
    
    def set_log_callback(self, log_callback):
        """Set the log callback after GUI is initialized"""
        self.log_callback = log_callback
        if not self.initialized:
            self.setup_sheet()
    
    def log_message(self, message):
        if self.log_callback:
            self.log_callback(message)
        else:
            print(f"[Sheets] {message}")
    
    def setup_sheet(self):
        if not USE_GOOGLE_SHEETS:
            self.log_message("Google Sheets integration disabled")
            return
        
        try:
            if not os.path.exists(self.credentials_file):
                self.log_message("❌ credentials.json file not found! Google Sheets disabled.")
                return
            
            scope = [
                "https://spreadsheets.google.com/feeds",
                "https://www.googleapis.com/auth/drive",
                "https://www.googleapis.com/auth/drive.file",
                "https://www.googleapis.com/auth/spreadsheets"
            ]
            
            creds = Credentials.from_service_account_file(self.credentials_file, scopes=scope)
            client = gspread.authorize(creds)
            
            try:
                self.sheet = client.open(self.sheet_name).sheet1
                self.log_message("✅ Google Sheets connected successfully!")
                self.initialized = True
                
                # Bug 4 fix: safely handle empty / headerless sheets
                try:
                    records = self.sheet.get_all_records()
                    if not records:
                        pass  # Headers exist but no data rows — that's fine
                except gspread.exceptions.GSpreadException:
                    # Sheet is truly empty (no header row) — create headers
                    headers = ["Timestamp", "UID", "Student Name", "Email", "Status", "Date"]
                    self.sheet.append_row(headers)
                    self.log_message("✅ Sheet headers created")
                    
            except gspread.SpreadsheetNotFound:
                self.log_message(f"❌ Spreadsheet '{self.sheet_name}' not found!")
                return
            except gspread.APIError as e:
                self.log_message(f"❌ Google API Error: {e}")
                return
                
        except Exception as e:
            self.log_message(f"❌ Google Sheets setup failed: {e}")
    
    def log_attendance(self, uid, name, email, status):
        """Queue a single attendance row for batch writing later."""
        if not USE_GOOGLE_SHEETS or self.sheet is None:
            return False
        
        try:
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            date = datetime.datetime.now().strftime("%Y-%m-%d")
            row = [timestamp, uid, name, email, status, date]
            
            with self._batch_lock:
                self._pending_rows.append(row)
            return True
        except Exception as e:
            self.log_message(f"❌ Failed to queue attendance row: {e}")
            return False
    
    def flush_attendance(self):
        """Write all pending attendance rows to Google Sheets in a single API call."""
        if not USE_GOOGLE_SHEETS or self.sheet is None:
            return
        
        with self._batch_lock:
            rows = list(self._pending_rows)
            self._pending_rows.clear()
        
        if not rows:
            return
        
        try:
            self.sheet.append_rows(rows)
            self.log_message(f"✅ Flushed {len(rows)} attendance record(s) to Google Sheets")
        except Exception as e:
            self.log_message(f"❌ Failed to flush to Google Sheets: {e}")
            # Put rows back so they can be retried
            with self._batch_lock:
                self._pending_rows.extend(rows)

# ==================== CAMERA UTILITIES ====================
class CameraUtils:
    _is_windows = platform.system() == 'Windows'
    
    @staticmethod
    def get_available_cameras(max_test=5):
        """Check available cameras and return list of working camera indices.
        Uses DirectShow on Windows for faster probing."""
        available_cameras = []
        backend = cv2.CAP_DSHOW if CameraUtils._is_windows else cv2.CAP_ANY
        
        for i in range(max_test):
            try:
                cap = cv2.VideoCapture(i, backend)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        available_cameras.append(i)
                        print(f"✅ Found camera at index {i}")
                    cap.release()
            except Exception:
                continue
        
        if not available_cameras:
            print("❌ No working cameras found!")
        else:
            print(f"✅ Found {len(available_cameras)} working camera(s): {available_cameras}")
            
        return available_cameras
    
    @staticmethod
    def open_camera(index):
        """Open a camera with platform-appropriate backend and fallback."""
        if CameraUtils._is_windows:
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
        # Fallback to default backend
        cap = cv2.VideoCapture(index)
        return cap

# ==================== ATTENDANCE PERSISTENCE ====================
class AttendanceStore:
    """Persists today's attendance to a date-stamped JSON file so data
    survives app restarts and duplicate marks are prevented."""
    
    def __init__(self):
        self.data_dir = "attendance_data"
        os.makedirs(self.data_dir, exist_ok=True)
    
    def _today_file(self):
        date_str = datetime.date.today().strftime("%Y-%m-%d")
        return os.path.join(self.data_dir, f"attendance_{date_str}.json")
    
    def load_today(self):
        """Load today's attendance records from disk."""
        try:
            with open(self._today_file(), 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return []
    
    def save(self, records):
        """Overwrite today's attendance file with current records."""
        with open(self._today_file(), 'w') as f:
            json.dump(records, f, indent=4)
    
    def get_present_uids_today(self):
        """Return the set of UIDs already marked present today."""
        records = self.load_today()
        return {r['uid'] for r in records if r.get('status') == 'present'}

# ==================== ATTENDANCE SYSTEM ====================
class AttendanceSystem:
    def __init__(self):
        # Core services
        self.face_db = FaceDatabase()
        self.email_service = EmailService(EMAIL_CONFIG)
        self.sheets_service = GoogleSheetsService()
        self.attendance_store = AttendanceStore()
        
        # Bug 6 fix: load persisted attendance from today
        self.attendance_log = self.attendance_store.load_today()
        
        self.selected_camera_index = 0
        self._camera_thread = None  # Track the active camera thread
        
        # Start with a default camera list; will be updated asynchronously
        self.available_cameras = [0]
        
        # Create GUI
        self.root = tk.Tk()
        self.root.title("FaceTrack Attend - Google Sheets Integrated")
        self.root.geometry("700x600")
        self.setup_gui()
        
        # Connect sheets service to GUI logging
        self.sheets_service.set_log_callback(self.log_message)
        self.update_sheets_status()
        
        # Log startup
        self.log_message("FaceTrack Attend System Started!")
        if not EMAIL_CONFIG['sender_email']:
            self.log_message("⚠️ Email not configured. Create a .env file — see .env.example")
        
        # Perf 5: probe cameras in background to avoid blocking startup
        threading.Thread(target=self._probe_cameras, daemon=True).start()
    
    # -------------------- Camera Helpers --------------------
    def _probe_cameras(self):
        """Probe cameras in background thread, then update UI on main thread."""
        cameras = CameraUtils.get_available_cameras()
        if cameras:
            self.available_cameras = cameras
        self.root.after(0, self._update_camera_dropdown)
    
    def _update_camera_dropdown(self):
        """Refresh the camera dropdown (must run on main thread)."""
        self.camera_dropdown['values'] = [f"Camera {i}" for i in self.available_cameras]
        self.camera_var.set(f"Camera {self.available_cameras[0]}")
        self.selected_camera_index = self.available_cameras[0]
        self.log_message(f"Found {len(self.available_cameras)} camera(s) available")
    
    def _is_camera_busy(self):
        """Check if another camera operation is already running."""
        if self._camera_thread and self._camera_thread.is_alive():
            self.log_message("⚠️ Camera is already in use. Please wait for it to finish.")
            return True
        return False
    
    # -------------------- Status --------------------
    def update_sheets_status(self):
        """Update the Google Sheets status label based on current connection status"""
        if USE_GOOGLE_SHEETS and self.sheets_service.sheet is not None:
            status_text = "✅ Connected"
            color = "green"
        else:
            status_text = "❌ Disconnected"
            color = "red"
        
        self.status_label.config(text=f"Google Sheets: {status_text}", fg=color)
    
    # -------------------- GUI Setup --------------------
    def setup_gui(self):
        # Main Frame
        main_frame = tk.Frame(self.root)
        main_frame.pack(pady=20)
        
        # Title
        title = tk.Label(main_frame, text="🎯 FaceTrack Attend + Google Sheets", font=("Arial", 18, "bold"))
        title.pack(pady=10)
        
        # Status Indicator
        status_frame = tk.Frame(main_frame)
        status_frame.pack(pady=5)
        
        # Initialize with temporary status — will be updated after sheets service setup
        self.status_label = tk.Label(status_frame, text="Google Sheets: Checking...", 
                                   font=("Arial", 10), fg="blue")
        self.status_label.pack()
        
        # Camera Selection Frame
        camera_frame = tk.Frame(main_frame)
        camera_frame.pack(pady=10)
        
        tk.Label(camera_frame, text="Select Camera:", font=("Arial", 10)).grid(row=0, column=0, padx=5)
        
        # Camera dropdown
        self.camera_var = tk.StringVar(value=f"Camera {self.available_cameras[0]}")
        self.camera_dropdown = ttk.Combobox(camera_frame, textvariable=self.camera_var, 
                                           values=[f"Camera {i}" for i in self.available_cameras],
                                           state="readonly", width=15)
        self.camera_dropdown.grid(row=0, column=1, padx=5)
        self.camera_dropdown.bind('<<ComboboxSelected>>', self.on_camera_select)
        
        # Refresh camera button
        tk.Button(camera_frame, text="🔄 Refresh Cameras", command=self.refresh_cameras,
                 bg="lightgray").grid(row=0, column=2, padx=5)
        
        # Buttons
        btn_frame = tk.Frame(main_frame)
        btn_frame.pack(pady=20)
        
        tk.Button(btn_frame, text="📷 Register New Student", command=self.register_student, 
                 width=22, height=2, bg="lightblue").grid(row=0, column=0, padx=8, pady=5)
        
        tk.Button(btn_frame, text="✅ Mark Attendance", command=self.mark_attendance, 
                 width=22, height=2, bg="lightgreen").grid(row=0, column=1, padx=8, pady=5)
        
        tk.Button(btn_frame, text="📋 View Absent Students", command=self.view_absent_students, 
                 width=22, height=2, bg="yellow").grid(row=1, column=0, padx=8, pady=5)
        
        tk.Button(btn_frame, text="📧 Notify Absent", command=self.notify_absent_students, 
                 width=22, height=2, bg="orange").grid(row=1, column=1, padx=8, pady=5)
        
        # Test Camera Button
        tk.Button(btn_frame, text="📹 Test Camera", command=self.test_camera, 
                 width=22, height=2, bg="pink").grid(row=2, column=0, padx=8, pady=5)
        
        # Google Sheets Button
        tk.Button(btn_frame, text="📊 View Google Sheet", command=self.view_google_sheet, 
                 width=22, height=2, bg="#34A853").grid(row=2, column=1, padx=8, pady=5)
        
        # Log Display
        log_label = tk.Label(main_frame, text="Activity Log:", font=("Arial", 12, "bold"))
        log_label.pack(pady=(20,5))
        
        self.log_text = scrolledtext.ScrolledText(main_frame, width=85, height=18)
        self.log_text.pack(pady=10)
    
    # -------------------- GUI Event Handlers --------------------
    def on_camera_select(self, event):
        """Handle camera selection from dropdown"""
        selected = self.camera_var.get()
        camera_index = int(selected.split()[-1])
        self.selected_camera_index = camera_index
        self.log_message(f"Selected camera: {selected}")
    
    def refresh_cameras(self):
        """Refresh available cameras list (in background)"""
        self.log_message("Refreshing camera list...")
        threading.Thread(target=self._probe_cameras, daemon=True).start()
    
    def view_google_sheet(self):
        """Open Google Sheets in browser"""
        import webbrowser
        webbrowser.open("https://docs.google.com/spreadsheets")
        self.log_message("Opening Google Sheets in browser...")
    
    # -------------------- Logging --------------------
    def _log_safe(self, message):
        """Thread-safe logging: schedule log_message on the main Tkinter thread."""
        self.root.after(0, self.log_message, message)
    
    def log_message(self, message):
        """Log message to GUI and console. Must be called from the main thread
        (use _log_safe from background threads)."""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        formatted_message = f"[{timestamp}] {message}\n"
        
        # Always print to console
        print(formatted_message.strip())
        
        # Update GUI if the widget exists
        if hasattr(self, 'log_text'):
            self.log_text.insert(tk.END, formatted_message)
            self.log_text.see(tk.END)
            self.root.update_idletasks()  # Perf 4: lighter than full update()
    
    # -------------------- Test Camera --------------------
    def test_camera(self):
        """Test the selected camera (in background thread)"""
        if self._is_camera_busy():
            return
        self._camera_thread = threading.Thread(target=self._test_camera_worker, daemon=True)
        self._camera_thread.start()
    
    def _test_camera_worker(self):
        """Camera test worker (runs in background thread)."""
        self._log_safe(f"Testing camera {self.selected_camera_index}...")
        cap = None
        try:
            cap = CameraUtils.open_camera(self.selected_camera_index)
            if not cap.isOpened():
                self._log_safe("❌ Failed to open camera!")
                return
            
            ret, frame = cap.read()
            if ret and frame is not None:
                self._log_safe(f"✅ Camera working! Preview will open for {CAMERA_TEST_SECONDS} seconds...")
                
                start_time = datetime.datetime.now()
                while (datetime.datetime.now() - start_time).seconds < CAMERA_TEST_SECONDS:
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        if frame.shape[1] > 800:
                            frame = cv2.resize(frame, (800, int(frame.shape[0] * 800 / frame.shape[1])))
                        cv2.imshow(f'Camera Test - Camera {self.selected_camera_index}', frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                self._log_safe("Camera test completed!")
            else:
                self._log_safe("❌ Cannot read from camera!")
        except Exception as e:
            self._log_safe(f"❌ Camera test error: {e}")
        finally:
            # Bug 5 fix: always release camera
            if cap is not None:
                cap.release()
            cv2.destroyAllWindows()
    
    # -------------------- Register Student --------------------
    def register_student(self):
        """Register a new student — collects info via dialogs, then opens camera in a thread."""
        # Collect student details on the main thread (Tkinter dialogs)
        uid = simpledialog.askstring("Input", "Enter Student UID:")
        if not uid:
            return
        
        # Check for duplicate UID
        if uid in self.face_db.students:
            messagebox.showwarning("Duplicate UID", f"UID '{uid}' is already registered!")
            return
        
        name = simpledialog.askstring("Input", "Enter Student Name:")
        if not name:
            return
        
        email = simpledialog.askstring("Input", "Enter Student Email:")
        if not email:
            return
        
        # Improvement: validate email format
        if not is_valid_email(email):
            messagebox.showerror("Invalid Email", f"'{email}' is not a valid email address.")
            return
        
        if self._is_camera_busy():
            return
        
        self._camera_thread = threading.Thread(
            target=self._register_student_worker, args=(uid, name, email), daemon=True
        )
        self._camera_thread.start()
    
    def _register_student_worker(self, uid, name, email):
        """Face capture & encoding worker (runs in background thread)."""
        self._log_safe(f"Registering student: {name} ({uid})")
        
        cap = None
        try:
            cap = CameraUtils.open_camera(self.selected_camera_index)
            if not cap.isOpened():
                self._log_safe(f"❌ Cannot open camera {self.selected_camera_index}!")
                return
            
            self._log_safe("Look at the camera and press SPACE to capture, ESC to cancel")
            self._log_safe("Make sure your face is well-lit and clearly visible")
            
            frame_count = 0
            last_face_locations = []  # Cached face locations for smooth display
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    self._log_safe("Failed to access camera")
                    break
                
                # Build display frame with instructions
                display_frame = frame.copy()
                cv2.putText(display_frame, "Press SPACE to capture", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(display_frame, "Press ESC to cancel", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # Perf 1: detect face every Nth frame on a downscaled image
                frame_count += 1
                if frame_count % PROCESS_EVERY_N_FRAMES == 0:
                    try:
                        small = cv2.resize(frame, (0, 0), fx=FACE_DETECT_SCALE, fy=FACE_DETECT_SCALE)
                        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                        locs = face_recognition.face_locations(rgb_small, model="hog")
                        inv = int(1 / FACE_DETECT_SCALE)
                        last_face_locations = [(t*inv, r*inv, b*inv, l*inv) for t, r, b, l in locs]
                    except Exception:
                        pass
                
                # Draw cached face rectangles on every frame for smooth preview
                if last_face_locations:
                    top, right, bottom, left = last_face_locations[0]
                    cv2.rectangle(display_frame, (left, top), (right, bottom), (0, 255, 0), 2)
                    cv2.putText(display_frame, "Face Detected!", (left, top-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                else:
                    cv2.putText(display_frame, "No Face Detected", (10, 90), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                if display_frame.shape[1] > 800:
                    display_frame = cv2.resize(display_frame, (800, int(display_frame.shape[0] * 800 / display_frame.shape[1])))
                
                cv2.imshow(f'Register Face - Camera {self.selected_camera_index}', display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == 32:  # SPACE — capture
                    self._log_safe("Processing captured image...")
                    
                    try:
                        # Use full-resolution frame for the actual encoding
                        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        face_locations = face_recognition.face_locations(rgb_frame, model="hog")
                        
                        if len(face_locations) == 0:
                            self._log_safe("❌ No face detected! Try again.")
                            continue
                        
                        self._log_safe(f"✅ Found {len(face_locations)} face(s)")
                        
                        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
                        
                        if len(face_encodings) > 0:
                            encoding_list = face_encodings[0].tolist()
                            self.face_db.add_student(uid, name, email, encoding_list)
                            self._log_safe(f"✅ Successfully registered {name}")
                            
                            # Show success image briefly
                            success_frame = frame.copy()
                            cv2.putText(success_frame, "REGISTRATION SUCCESSFUL!", (50, 50), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                            cv2.putText(success_frame, "Face captured and stored", (50, 100), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            if success_frame.shape[1] > 800:
                                success_frame = cv2.resize(success_frame, (800, int(success_frame.shape[0] * 800 / success_frame.shape[1])))
                            cv2.imshow('Registration Successful', success_frame)
                            cv2.waitKey(2000)
                            
                            # Bug 9 fix: queue welcome email (non-blocking)
                            welcome_msg = (
                                f"Hello {name}!\n\n"
                                f"You have been successfully registered in FaceTrack Attend system.\n"
                                f"Your UID: {uid}\n\n"
                                f"You will receive attendance notifications via email."
                            )
                            self.email_service.send_email(email, "Welcome to FaceTrack Attend", welcome_msg)
                            break
                        else:
                            self._log_safe("❌ Face encoding failed! Try again with different angle.")
                    except Exception as e:
                        self._log_safe(f"❌ Error processing image: {e}")
                
                elif key == 27:  # ESC — cancel
                    self._log_safe("Registration cancelled")
                    break
        except Exception as e:
            self._log_safe(f"❌ Registration error: {e}")
        finally:
            # Bug 5 fix: always release camera
            if cap is not None:
                cap.release()
            cv2.destroyAllWindows()
    
    # -------------------- Mark Attendance --------------------
    def mark_attendance(self):
        """Start attendance marking (launches camera in background thread)."""
        if self._is_camera_busy():
            return
        self._camera_thread = threading.Thread(target=self._mark_attendance_worker, daemon=True)
        self._camera_thread.start()
    
    def _mark_attendance_worker(self):
        """Face recognition attendance loop (runs in background thread)."""
        self._log_safe("Starting attendance marking...")
        
        # Perf 2: load pre-computed numpy arrays
        known_face_map = self.face_db.get_known_faces()
        
        if not known_face_map:
            self._log_safe("❌ No students registered! Please register students first.")
            return
        
        known_uids = list(known_face_map.keys())
        known_faces = [known_face_map[uid] for uid in known_uids]
        known_names = [self.face_db.students[uid]['name'] for uid in known_uids]
        
        self._log_safe(f"Loaded {len(known_faces)} registered faces")
        
        cap = None
        try:
            cap = CameraUtils.open_camera(self.selected_camera_index)
            if not cap.isOpened():
                self._log_safe(f"❌ Cannot open camera {self.selected_camera_index}!")
                return
            
            # Bug 7 fix: load UIDs already marked today to prevent duplicates
            attendance_marked = self.attendance_store.get_present_uids_today()
            if attendance_marked:
                self._log_safe(f"ℹ️ {len(attendance_marked)} student(s) already marked today")
            
            start_time = datetime.datetime.now()
            frame_count = 0
            last_results = []  # Cache detection results for smooth drawing
            
            self._log_safe(f"Camera {self.selected_camera_index} active. Looking for faces... (Press Q to stop)")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                display_frame = frame.copy()
                frame_count += 1
                
                # Perf 1: only run face detection every Nth frame on downscaled image
                if frame_count % PROCESS_EVERY_N_FRAMES == 0:
                    try:
                        small = cv2.resize(frame, (0, 0), fx=FACE_DETECT_SCALE, fy=FACE_DETECT_SCALE)
                        rgb_small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                        
                        face_locations_small = face_recognition.face_locations(rgb_small, model="hog")
                        face_encodings = face_recognition.face_encodings(rgb_small, face_locations_small)
                        
                        # Scale face locations back to original frame size
                        inv = int(1 / FACE_DETECT_SCALE)
                        face_locations = [(t*inv, r*inv, b*inv, l*inv) for t, r, b, l in face_locations_small]
                        
                        last_results = []
                        for face_encoding, face_location in zip(face_encodings, face_locations):
                            matches = face_recognition.compare_faces(known_faces, face_encoding, tolerance=FACE_MATCH_TOLERANCE)
                            face_distances = face_recognition.face_distance(known_faces, face_encoding)
                            
                            name = "Unknown"
                            color = (0, 0, 255)  # Red for unknown
                            
                            best_match_index = None
                            if len(face_distances) > 0:
                                best_match_index = np.argmin(face_distances)
                            
                            if best_match_index is not None and matches[best_match_index]:
                                uid = known_uids[best_match_index]
                                student = self.face_db.students[uid]
                                name = student['name']
                                confidence = 1.0 - face_distances[best_match_index]
                                
                                if uid not in attendance_marked:
                                    attendance_marked.add(uid)
                                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                    
                                    record = {
                                        'uid': uid,
                                        'name': student['name'],
                                        'email': student['email'],
                                        'timestamp': timestamp,
                                        'status': 'present'
                                    }
                                    self.attendance_log.append(record)
                                    # Bug 6 fix: persist immediately
                                    self.attendance_store.save(self.attendance_log)
                                    
                                    # Perf 6: queue for batch Google Sheets write
                                    self.sheets_service.log_attendance(uid, student['name'], student['email'], 'present')
                                    
                                    self._log_safe(f"✅ Marked present: {student['name']} ({confidence:.0%} confidence)")
                                    
                                    color = (0, 255, 0)  # Green for newly marked
                                    
                                    # Bug 9 fix: queue email (non-blocking)
                                    notification_msg = (
                                        f"Hello {student['name']}!\n\n"
                                        f"Your attendance has been marked on {timestamp}.\n"
                                        f"Status: PRESENT\n\nThank you!"
                                    )
                                    self.email_service.send_email(student['email'], "Attendance Marked - Present", notification_msg)
                                else:
                                    color = (255, 255, 0)  # Yellow for already marked
                            
                            last_results.append((face_location, name, color))
                    except Exception as e:
                        self._log_safe(f"❌ Error processing frame: {e}")
                
                # Draw cached results on every frame for smooth video display
                for face_location, name, color in last_results:
                    top, right, bottom, left = face_location
                    cv2.rectangle(display_frame, (left, top), (right, bottom), color, 2)
                    cv2.putText(display_frame, name, (left, top-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # HUD overlay
                cv2.putText(display_frame, "Press Q to stop attendance marking", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, f"Marked: {len(attendance_marked)} students", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(display_frame, "Google Sheets: Active" if USE_GOOGLE_SHEETS else "Google Sheets: Inactive", 
                           (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                if display_frame.shape[1] > 800:
                    display_frame = cv2.resize(display_frame, (800, int(display_frame.shape[0] * 800 / display_frame.shape[1])))
                
                cv2.imshow(f'Mark Attendance - Camera {self.selected_camera_index}', display_frame)
                
                elapsed = (datetime.datetime.now() - start_time).seconds
                if (cv2.waitKey(1) & 0xFF == ord('q')) or elapsed > ATTENDANCE_TIMEOUT_SECONDS:
                    break
        
        except Exception as e:
            self._log_safe(f"❌ Attendance error: {e}")
        finally:
            # Bug 5 fix: always release camera
            if cap is not None:
                cap.release()
            cv2.destroyAllWindows()
            
            # Perf 6: flush all batched rows to Google Sheets in one API call
            self.sheets_service.flush_attendance()
            
            self._log_safe(f"Attendance marking completed. Total marked today: {len(attendance_marked)} students.")
    
    # -------------------- View / Notify Absent --------------------
    def view_absent_students(self):
        # Bug 6 fix: use persisted store for accurate absent list
        present_uids = self.attendance_store.get_present_uids_today()
        all_students = self.face_db.get_all_students()
        
        absent_students = []
        for uid, student in all_students.items():
            if uid not in present_uids:
                absent_students.append(f"{student['name']} ({uid}) - {student['email']}")
        
        if absent_students:
            message = "Absent Students:\n" + "\n".join(absent_students)
        else:
            message = "No absent students today!"
        
        messagebox.showinfo("Absent Students", message)
        self.log_message(f"Viewed absent students: {len(absent_students)} absent")
    
    def notify_absent_students(self):
        """Notify absent students via email and log them to Google Sheets."""
        present_uids = self.attendance_store.get_present_uids_today()
        all_students = self.face_db.get_all_students()
        
        absent_emails = []
        for uid, student in all_students.items():
            if uid not in present_uids:
                timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                absent_msg = (
                    f"Hello {student['name']}!\n\n"
                    f"You have been marked ABSENT for today ({timestamp}).\n"
                    f"Please contact administration if this is incorrect.\n\n"
                    f"UID: {uid}"
                )
                
                absent_emails.append((student['email'], "Attendance Alert - Absent", absent_msg))
                self.sheets_service.log_attendance(uid, student['name'], student['email'], 'absent')
                self.log_message(f"📧 Queued absent notification for {student['name']}")
        
        # Perf 6: flush all absent records to Google Sheets in one batch
        self.sheets_service.flush_attendance()
        
        # Perf 3: send all absent emails over a single SMTP connection in background
        if absent_emails:
            threading.Thread(
                target=self._send_absent_batch, args=(absent_emails,), daemon=True
            ).start()
        
        self.log_message(f"Absent notifications queued for {len(absent_emails)} students")
        messagebox.showinfo("Notifications", f"Absent notifications queued for {len(absent_emails)} students")
    
    def _send_absent_batch(self, emails):
        """Send absent emails over a single SMTP connection (background thread)."""
        sent = self.email_service.send_batch(emails)
        self._log_safe(f"Absent notifications completed: {sent}/{len(emails)} students notified")

    def run(self):
        self.root.mainloop()

# ==================== RUN THE SYSTEM ====================
if __name__ == "__main__":
    if not os.path.exists("students.json"):
        print("Initializing system for first use...")
    
    system = AttendanceSystem()
    system.run()
