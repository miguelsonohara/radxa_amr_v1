# PROMPT THI CÔNG OTA CHO AGENT 1: AMR CORE & OTA BACKEND ENGINE
**Thư mục làm việc (Workspace):** `/home/rctrobot/radxa_amr_v1`  
**Yêu cầu nghiệp vụ mới:** Toàn bộ quá trình OTA được kích hoạt từ **Trang Local Web Kiosk** (Port 5000/5001 khi có Wi-Fi). Khi người dùng nhấn nút OTA trên Web, hệ thống sẽ kiểm tra phiên bản mới, bước vào trạng thái **Load/Chặn toàn màn hình** (phục vụ cập nhật an toàn), và chỉ khi hoàn tất 100% (hoặc tự phục hồi rollback xong), robot mới mở khóa và tiếp tục hoạt động như bình thường.

---

## 0. NGUYÊN TẮC HỆ THỐNG & TRẠNG THÁI TIẾN TRÌNH (STATE MACHINE)
Để trang Web hiển thị chính xác trạng thái Load và thanh tiến trình thời gian thực, Agent 1 phải xây dựng **Bộ máy trạng thái OTA (OTA State Machine)** trong [`scripts/robot_agent.py`](file:///home/rctrobot/radxa_amr_v1/scripts/robot_agent.py) với các bước rõ ràng:

```text
[IDLE] 
  │ (Người dùng bấm nút "CẬP NHẬT" trên Web)
  ▼
[CHECKING_SAFETY]  ──> Đảm bảo robot đứng yên (/cmd_vel == 0)
  ▼
[DOWNLOADING]      ──> Tải gói phát hành .tar.gz (Cập nhật % tải về)
  ▼
[VERIFYING]        ──> Đối chiếu mã SHA-256
  ▼
[EXTRACTING]       ──> Giải nén vào /home/rctrobot/ota/releases/amr_vX.Y.Z/
  ▼
[SWITCHING_LINK]   ──> Hoán đổi Atomic Symlink trỏ vào phiên bản mới
  ▼
[RESTARTING]       ──> Khởi động lại robot_bringup.service
  ▼
[HEALTHCHECK]      ──> Watchdog kiểm tra trong tối đa 45 giây (/odom, Nav2 active)
  ├── NẾU THÀNH CÔNG: Chuyển sang [COMPLETED] ──> Web tắt Loading, hoạt động bình thường!
  └── NẾU THẤT BẠI:   Chuyển sang [ROLLING_BACK] ──> Tự trỏ lại bản cũ ──> [ROLLED_BACK]
```

---

## GIAI ĐOẠN 1: BẢO TOÀN DỮ LIỆU ĐỘNG (BẢN ĐỒ & HOME POSE)
### Mục tiêu:
Tách biệt toàn bộ file cấu hình người dùng và bản đồ SLAM ra khỏi thư mục chứa source code, đảm bảo khi hoán đổi phiên bản phần mềm thì robot không bị mất bản đồ hoặc điểm Home.

### Nhiệm vụ cụ thể:
1. Tạo thư mục dữ liệu hệ thống độc lập:
   ```bash
   mkdir -p /home/rctrobot/robot_data/maps
   mkdir -p /home/rctrobot/robot_data/config
   ```
2. Di chuyển các bản đồ hiện có từ `/home/rctrobot/radxa_amr_v1/map/` sang `/home/rctrobot/robot_data/maps/`.
3. Trong [`scripts/robot_agent.py`](file:///home/rctrobot/radxa_amr_v1/scripts/robot_agent.py), cập nhật các đường dẫn hằng số:
   ```python
   MAPS_DIR = Path("/home/rctrobot/robot_data/maps")
   HOME_POSE_FILE = Path("/home/rctrobot/robot_data/home_pose.json")
   LAST_SAVED_MAP_FILE = Path("/home/rctrobot/robot_data/last_saved_map.txt")
   ```
4. Tạo symlink tương thích ngược từ `/home/rctrobot/radxa_amr_v1/map` trỏ sang `/home/rctrobot/robot_data/maps`.

---

## GIAI ĐOẠN 2: XÂY DỰNG `ota_engine.py` VỚI TIẾN TRÌNH REPORT REAL-TIME
### Mục tiêu:
Tạo module [`scripts/ota_engine.py`](file:///home/rctrobot/radxa_amr_v1/scripts/ota_engine.py) đóng vai trò bộ máy thực thi OTA đa luồng, liên tục cập nhật trạng thái ra một cấu trúc bộ nhớ / file JSON để Web có thể poll tiến trình.

### Nhiệm vụ cụ thể:
1. Cấu trúc thư mục OTA trên bo mạch:
   ```bash
   mkdir -p /home/rctrobot/ota/releases
   mkdir -p /home/rctrobot/ota/staging
   ```
2. Viết class `OTAEngine`:
   - Quản lý biến trạng thái `state = { "stage": "IDLE", "progress": 0, "message": "Sẵn sàng", "error": None }`.
   - **`check_safety()`**: Kiểm tra nếu `/cmd_vel` đang có giá trị lớn hơn 0 hoặc Nav2 đang chạy hành trình di chuyển thì ném ngoại lệ `ROBOT_IN_MOTION_CANNOT_UPDATE`.
   - **`download(url, sha256_expected)`**:
     - Cập nhật `stage = "DOWNLOADING"`.
     - Tải file dạng stream theo chunk và tính toán phần trăm hoàn thành `progress: 10% -> 60%`.
     - Sau khi tải xong, đổi `stage = "VERIFYING"` (`progress: 70%`), kiểm tra hash SHA-256. Nếu sai lệch, xóa ngay file và trả về lỗi `CHECKSUM_FAILED`.
   - **`apply(version_tag)`**:
     - Đổi `stage = "EXTRACTING"` (`progress: 80%`), giải nén tarball vào `/home/rctrobot/ota/releases/amr_<version>/`.
     - Đổi `stage = "SWITCHING_LINK"` (`progress: 85%`), hoán đổi Atomic Symlink:
       ```bash
       ln -sfn /home/rctrobot/ota/releases/amr_<version> /home/rctrobot/radxa_amr_next
       mv -Tf /home/rctrobot/radxa_amr_next /home/rctrobot/radxa_amr_current
       ```
   - **`watchdog_and_verify()`**:
     - Đổi `stage = "RESTARTING"` (`progress: 90%`), gọi `sudo systemctl restart robot_bringup.service`.
     - Đổi `stage = "HEALTHCHECK"` (`progress: 95%`), lắng nghe trong tối đa 45 giây:
       * Kiểm tra service có `active` không.
       * Lắng nghe topic `/odom` nhận message thành công.
     - **Nếu thành công:** Đổi `stage = "COMPLETED"`, `progress = 100`, ghi nhận phiên bản mới vào `ota_state.json`. Xóa bớt các bản cũ, **chỉ giữ lại 2 bản gần nhất** trong `/home/rctrobot/ota/releases/` để giữ dung lượng đệm luôn dưới 1GB.
     - **Nếu thất bại:** Đổi `stage = "ROLLING_BACK"`, trỏ symlink ngược về bản cũ, restart service, sau đó đổi `stage = "ROLLED_BACK"`, `error = "Health check failed: micro-ROS /odom timeout"`.

---

## GIAI ĐOẠN 3: TÍCH HỢP REST API VÀO `robot_agent.py` (PORT 5001)
### Mục tiêu:
Cung cấp các API endpoint cho Web UI (Port 5000) gọi sang Port 5001.

### Nhiệm vụ cụ thể:
1. Mở [`scripts/robot_agent.py`](file:///home/rctrobot/radxa_amr_v1/scripts/robot_agent.py) và tích hợp các route trong `RobotAgentHTTPHandler`:
   - **`GET /api/ota/status`**:
     Trả về ngay lập tức trạng thái của OTA State Machine:
     ```json
     {
       "success": true,
       "current_version": "v1.0.0",
       "latest_version": "v1.1.0",
       "stage": "DOWNLOADING", // IDLE | CHECKING_SAFETY | DOWNLOADING | VERIFYING | EXTRACTING | RESTARTING | HEALTHCHECK | COMPLETED | ROLLED_BACK
       "progress": 45,
       "message": "Đang tải bản cập nhật từ máy chủ (45%)...",
       "error": null,
       "is_busy": true, // true khi đang trong quá trình update, Web sẽ dựa vào đây để chặn thao tác
       "free_disk_mb": 7200
     }
     ```
   - **`POST /api/ota/check`**:
     Kiểm tra kết nối internet và truy vấn GitHub Releases API / server phát hành để tìm phiên bản mới hơn phiên bản hiện tại. Trả về `{"has_update": true, "latest_version": "v1.1.0", "release_notes": "...", "download_url": "...", "sha256": "..."}`.
   - **`POST /api/ota/apply`**:
     Nhận payload thông tin bản mới và kích hoạt luồng background `threading.Thread(target=ota_engine.run_full_update, args=(data,)).start()`. Trả về `{ "success": true, "message": "Quá trình cập nhật đã bắt đầu." }`.
   - **`POST /api/ota/rollback`**:
     Cho phép gọi phục hồi thủ công về bản trước đó nếu người dùng yêu cầu.

---

## GIAI ĐOẠN 4: THIẾT LẬP CI/CD ĐÓNG GÓI SẴN BUNDLE TRÊN GITHUB ACTIONS
### Mục tiêu:
Không biên dịch C++ trên bo mạch BPI-CM4-IO. Tất cả file nén release phải được tạo tự động khi tạo Git Tag.

### Nhiệm vụ cụ thể:
1. Tạo `.github/workflows/build_ota_release.yml`:
   - Trigger khi có Git Tag dạng `v*`.
   - Đóng gói toàn bộ cây thư mục cần thiết gồm `install/`, `src/`, model AI `yolo11n-pose.onnx` thành `radxa_amr_vX.Y.Z_arm64.tar.gz`.
   - Sinh file checksum `sha256.txt`.
   - Upload tự động vào GitHub Releases.
2. Viết tài liệu bàn giao `OTA_GUIDE.md`.

---

## TIÊU CHÍ NGHIỆM THU AGENT 1:
- [ ] Khi đang thực hiện `POST /api/ota/apply`, gọi `GET /api/ota/status` phải trả về đúng chuỗi trạng thái (`progress` tăng dần từ 0 đến 100).
- [ ] Khi có lỗi xảy ra, hệ thống tự động hoàn nguyên về phiên bản trước và đổi `stage` sang `ROLLED_BACK`.
- [ ] Không làm gián đoạn hay treo server HTTP Port 5001.
