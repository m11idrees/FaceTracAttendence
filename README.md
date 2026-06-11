# FaceTrack Attend

A comprehensive Face Recognition-based Attendance System with Google Sheets integration and automated Email Notifications.

## Features

- **Real-Time Face Recognition:** Detects and recognizes registered students using webcam feeds.
- **Google Sheets Integration:** Automatically logs attendance (Present/Absent) to a connected Google Sheet.
- **Email Notifications:** Sends automated emails to students upon registration, when marked present, and when marked absent.
- **Local Persistence:** Caches attendance data locally to prevent duplicate marking across app restarts within the same day.
- **Background Processing:** Camera operations and email sending are handled in background threads to keep the GUI responsive.
- **Multi-Camera Support:** Detects and allows selection between multiple connected cameras.

## Prerequisites

- Python 3.8+ (Python 3.13 supported)
- A webcam
- A Google Cloud Project with Google Sheets API enabled (if using Sheets integration)
- A Gmail account with an App Password (if using email notifications)

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/FaceTrackAttend.git
cd FaceTrackAttend
```

### 2. Install Dependencies

You will need several dependencies. Note that `dlib` can be tricky to install on Windows because it requires C++ Build Tools. To avoid this, we recommend installing the pre-compiled `dlib-bin`.

```bash
# Install core dependencies
pip install opencv-python numpy pandas gspread google-auth python-dotenv

# Install dlib (pre-compiled binary for Windows)
pip install dlib-bin

# Install face-recognition without its dlib dependency (since we use dlib-bin)
pip install --no-deps face-recognition
pip install click face-recognition-models
```

*(Alternatively, if you have Visual Studio C++ Build Tools installed, you can simply run `pip install face_recognition`.)*

### 3. Configure Email Setup

To enable email notifications, you need to provide your SMTP credentials.

1. Rename the `.env.example` file to `.env`:
   ```bash
   # On Windows (Command Prompt)
   copy .env.example .env
   # On Linux/macOS/PowerShell
   cp .env.example .env
   ```
2. Edit the `.env` file and fill in your details:
   - `SENDER_EMAIL`: Your Gmail address.
   - `SENDER_PASSWORD`: Your Gmail **App Password**. (You must enable 2-Step Verification on your Google account to create an App Password).

### 4. Configure Google Sheets Integration

If you want the system to log attendance to Google Sheets:

1. Go to the [Google Cloud Console](https://console.cloud.google.com/).
2. Create a new project and enable the **Google Sheets API** and **Google Drive API**.
3. Create a **Service Account** and download its JSON key file.
4. Rename the downloaded file to `credentials.json` and place it in the root folder of this project.
5. In your Google Drive, create a new Google Sheet and name it exactly: `FaceTrack Attendance` (or update `self.sheet_name` in the code).
6. **Important:** Share the Google Sheet with the `client_email` found inside your `credentials.json` file, giving it "Editor" access.

## Running the Application

Once everything is set up, run the system:

```bash
python attendance_system.py
```

### First Use:
1. The app will detect your cameras. Select one and click **Refresh Cameras** if needed.
2. Click **Register New Student** to add faces to the database. Follow the on-screen prompts.
3. Click **Mark Attendance** to start the recognition loop. Press `Q` to stop.
4. Use **View Absent Students** or **Notify Absent** at the end of the day to handle absentees.

## Important Notes on Security

- **Never commit `credentials.json` or `.env` to GitHub!** The provided `.gitignore` file is configured to ignore these files to keep your secrets safe.
- The student database (`students.json`) and face encodings (`face_encodings.json`) are stored locally in the project folder and are also git-ignored.

## License

MIT License
