#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include "esp_camera.h"
#include "img_converters.h"
#include "esp_heap_caps.h"
#include "model_data_v9.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include <math.h>
#include <stdlib.h>

const char* ssid = "A15.06-TP-Link";
const char* pass = "boiboi1910";

WebServer web(80);
HardwareSerial MotorUART(1);
const int MOTOR_UART_TX = 1;


#define XCLK 15
#define SDA 4
#define SCL 5
#define VSYNC 6
#define HREF 7
#define PCLK 13

#define IMG_W 640
#define IMG_H 480
#define AI_W 64
#define AI_H 64

uint8_t* rgbBuffer = nullptr;
uint8_t* webSmall = nullptr;


#define CAM_W IMG_W
#define CAM_H IMG_H
#define ARENA_SIZE (96 * 1024)
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
tflite::MicroMutableOpResolver<8> resolver;
TfLiteTensor* input = nullptr;
uint8_t* tensorArena = nullptr;
struct AIResult {
  bool line = false;
  int contrast = 0, darkArea = 0;
  int corner = 0;
  int cornerY = -1;
  float bottom = 0, upper = 0;
  bool bottomOK = false, upperOK = false;
};
float heading = 0, offset = 0, confidence = 0;
int turn = 1;
bool lineFound = false;
void preprocess(AIResult& r);


bool ready = false;
bool camReady = false;
bool reverseSteer = false;
bool mirrorCamera = false;

float rawSteer = 0;
float steer = 0;
float smoothSteer = 0;

float threshold = 0.20f;

unsigned long inferenceMs = 0;
unsigned long lastPredict = 0;
unsigned long frameCount = 0;
unsigned long aiCount = 0;

String status = "STARTING";

bool initCam() {
  camera_config_t c = {};

  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;

  c.pin_d0 = 11;
  c.pin_d1 = 9;
  c.pin_d2 = 8;
  c.pin_d3 = 10;
  c.pin_d4 = 12;
  c.pin_d5 = 18;
  c.pin_d6 = 17;
  c.pin_d7 = 16;

  c.pin_xclk = XCLK;
  c.pin_pclk = PCLK;
  c.pin_vsync = VSYNC;
  c.pin_href = HREF;
  c.pin_sccb_sda = SDA;
  c.pin_sccb_scl = SCL;

  c.pin_pwdn = -1;
  c.pin_reset = -1;

  c.xclk_freq_hz = 20000000;

  c.pixel_format = PIXFORMAT_RGB565;
  c.frame_size = FRAMESIZE_VGA;
  c.jpeg_quality = 25;

  c.fb_count = 1;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_WHEN_EMPTY;

  esp_err_t err = esp_camera_init(&c);

  if (err != ESP_OK) {
    Serial.printf("CAMERA ERROR: 0x%x\n", err);
    return false;
  }

  sensor_t* s = esp_camera_sensor_get();

  if (s) {
    Serial.printf("SENSOR PID: 0x%04X\n", (unsigned)s->id.PID);
    s->set_hmirror(s, 0);
    s->set_vflip(s, 0);
  }

  return true;
}

bool initModel() {
  model = tflite::GetModel(model_data);

  if (model->version() != TFLITE_SCHEMA_VERSION)
    return false;

  resolver.AddConv2D();
  resolver.AddFullyConnected();
  resolver.AddPack();
  resolver.AddReshape();
  resolver.AddShape();
  resolver.AddSoftmax();
  resolver.AddStridedSlice();
  resolver.AddTanh();

  tensorArena = (uint8_t*)heap_caps_malloc(
    ARENA_SIZE,
    MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
  );

  

  if (!tensorArena)
    return false;

  interpreter = new tflite::MicroInterpreter(
    model,
    resolver,
    tensorArena,
    ARENA_SIZE
  );

  if (interpreter->AllocateTensors() != kTfLiteOk)
    return false;

  input = interpreter->input(0);

  if (input->type != kTfLiteInt8 ||
      input->bytes != 4096 ||
      input->params.scale <= 0 ||
      input->dims->size != 4 ||
      input->dims->data[0] != 1 ||
      input->dims->data[1] != 64 ||
      input->dims->data[2] != 64 ||
      input->dims->data[3] != 1)
    return false;

  if (interpreter->outputs_size() != 3)
    return false;

  for (int i = 0; i < 3; i++) {
    TfLiteTensor* t = interpreter->output(i);

    if (t->type != kTfLiteInt8 ||
        t->params.scale <= 0)
      return false;
  }

  if (interpreter->output(0)->bytes != 1 ||
      interpreter->output(1)->bytes != 1 ||
      interpreter->output(2)->bytes != 3)
    return false;

  Serial.println("MODEL V9 READY");

  Serial.printf(
    "ARENA USED: %u bytes\n",
    (unsigned)interpreter->arena_used_bytes()
  );

  return true;
}

float dequant(TfLiteTensor* t, int i) {
  return (t->data.int8[i] -
          t->params.zero_point) *
          t->params.scale;
}

void preprocess(AIResult& r) {
  static uint8_t gray[4096];

  int minGray = 255;
  int maxGray = 0;

  const float invScale =
    1.0f / (255.0f * input->params.scale);

  const int zp = input->params.zero_point;
  static int8_t lut[256];
  static bool lutReady = false;
  if (!lutReady) {
    for (int v=0; v<256; ++v) lut[v] = constrain((int)roundf(v*invScale)+zp,-128,127);
    lutReady = true;
  }

  for (int y = 0; y < 64; y++) {
    int yStart = y * 15;
    int yEnd = yStart + 15;

    for (int x = 0; x < 64; x++) {
      int sum = 0;

      for (int sy = yStart / 2;
           sy <= (yEnd - 1) / 2;
           sy++) {

        int wy =
          min(yEnd, (sy + 1) * 2) -
          max(yStart, sy * 2);

        const uint8_t* p =
          rgbBuffer + (sy * CAM_W + x * 10) * 3;

        for (int k = 0; k < 10; k++, p += 3) {
          sum += (
            (77 * p[2] +
             150 * p[1] +
             29 * p[0] + 128) >> 8
          ) * wy;
        }
      }

      int v = (sum + 75) / 150;

      gray[y * 64 + x] = v;

      if (v < minGray) minGray = v;
      if (v > maxGray) maxGray = v;

      input->data.int8[y * 64 + x] = lut[v];
    }
  }

  r.contrast = maxGray - minGray;

  int threshold =
    minGray + r.contrast * 0.35f;

  int dark = 0;
  int bottomDark = 0;

  int bx=0,bn=0,ux=0,un=0;
  for (int i = 0; i < 4096; i++) {
    if (gray[i] < threshold) {
      dark++;
      int y=i>>6, x=i&63;
      if(y>=48){bx+=x;bn++;}
      if(y>=12 && y<32){ux+=x;un++;}

      if (i >= 2048)
        bottomDark++;
    }
  }

  r.darkArea = dark;

  r.line =
    r.contrast >= 40 &&
    dark >= 35 &&
    dark <= 1800 &&
    bottomDark >= 15;
  r.bottomOK=bn>=20 && bn<=600;
  r.upperOK=un>=20 && un<=650;
  r.bottom=bn?bx/(float)bn:31.5f;
  r.upper=un?ux/(float)un:31.5f;
  int leftVotes=0,rightVotes=0,leftY=-1,rightY=-1;
  if(r.line && r.bottomOK){
    for(int y=22;y<55;y++){
      int a=0,b=0;
      while(a<64){
        if(gray[y*64+a]>=threshold){a++;continue;}
        b=a;while(b<64 && gray[y*64+b]<threshold)b++;
        if(b-a>=22 && a<=r.bottom+6 && b>=r.bottom-6){
          float l=r.bottom-a, rr=b-1-r.bottom;
          if(l>=16 && l>rr+10){leftVotes++;leftY=y;}
          if(rr>=16 && rr>l+10){rightVotes++;rightY=y;}
        }
        a=b;
      }
    }
  }
  if(leftVotes>=3 && leftVotes>rightVotes+2){r.corner=-1;r.cornerY=leftY;}
  if(rightVotes>=3 && rightVotes>leftVotes+2){r.corner=1;r.cornerY=rightY;}

}

int lockedTurn=0, turnSteps=0, centeredFrames=0;
bool turnBlocked=false;
unsigned long turnStart=0;
int commandDir=0;
void haltDrive(const char* reason){
  MotorUART.println("STOP"); commandDir=0; status=reason;
}
void resetTurn(){lockedTurn=0;turnSteps=0;centeredFrames=0;turnBlocked=false;}
void stepDrive(int l,int r,int ms,const char* reason){
  if(reverseSteer){int t=l;l=r;r=t;}
  commandDir=(l>r)?1:(l<r?-1:0);
  MotorUART.printf("STEP,%d,%d,%d\n",l,r,ms);
  status=reason;
}
void predict(camera_fb_t* fb) {
  unsigned long start=millis();
  lineFound=false; confidence=0;
  if(!fb || !fb->buf || fb->width!=IMG_W || fb->height!=IMG_H ||
     fb->format!=PIXFORMAT_RGB565 || fb->len!=IMG_W*IMG_H*2 ||
     !fmt2rgb888(fb->buf,fb->len,fb->format,rgbBuffer)){
    resetTurn();haltDrive("CAMERA ERROR");return;
  }
  AIResult r; preprocess(r);
  if(interpreter->Invoke()!=kTfLiteOk){resetTurn();haltDrive("INFERENCE ERROR");return;}
  heading=dequant(interpreter->output(0),0);
  offset=dequant(interpreter->output(1),0);
  float p[3];turn=0;
  for(int i=0;i<3;i++){p[i]=dequant(interpreter->output(2),i);if(p[i]>p[turn])turn=i;}
  confidence=p[turn];lineFound=r.line;
  inferenceMs=millis()-start;lastPredict=millis();aiCount++;
  if(!isfinite(heading)||!isfinite(offset)||!isfinite(confidence)||inferenceMs>450){
    resetTurn();haltDrive("AI INVALID / SLOW");return;
  }
  if(!r.line || !r.bottomOK){
    resetTurn();haltDrive("NO NEAR LINE");return;
  }
  float geo=(r.bottom-31.5f)/31.5f;
  float look=r.upperOK?(r.upper-r.bottom)/31.5f:0;
  rawSteer=constrain(0.85f*geo+0.35f*look,-1.0f,1.0f);
  if(r.corner && r.cornerY>=45 && confidence>=0.65f && turn== (r.corner<0?0:2)){
    rawSteer=r.corner*0.85f;
  }
  steer=reverseSteer?-rawSteer:rawSteer;smoothSteer=steer;
  // Re-evaluate each image; never latch a turn or repeat blind pivots.
  if(fabsf(rawSteer)<0.10f){
    resetTurn();stepDrive(160,160,45,"TRACK STRAIGHT");
  }else{
    int dir=rawSteer<0?-1:1;
    if(dir!=lockedTurn){lockedTurn=dir;turnSteps=0;}
    int inner=constrain((int)(155-190*fabsf(rawSteer)),0,145);
    int outer=185;
    int ms= fabsf(rawSteer)>0.55f?80:60;
    turnSteps++;
    if(dir<0)stepDrive(inner,outer,ms,"TRACK LEFT");
    else stepDrive(outer,inner,ms,"TRACK RIGHT");
  }
  Serial.printf("V9 FSM | %s | H=%.3f O=%.3f CONF=%.2f LINE=%d CORNER=%d LOCK=%d STEPS=%d TIME=%lu\n",status.c_str(),heading,offset,confidence,lineFound,r.corner,lockedTurn,turnSteps,inferenceMs);
}

const char PAGE[] PROGMEM = R"HTML(
<!DOCTYPE html><html lang="vi"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
*{box-sizing:border-box}body{margin:0;background:#0b1220;color:#e5edf7;font:14px Arial,sans-serif;padding:12px}header{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}h1{font-size:19px;margin:0}small{color:#94a3b8}.layout{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:12px;max-width:1250px;margin:auto}.panel{background:#152235;border:1px solid #293a50;border-radius:12px;padding:12px;min-width:0}.video{position:relative;background:#000;border-radius:8px;overflow:hidden}img{width:100%;max-height:62vh;object-fit:contain;display:block;aspect-ratio:4/3}.foot{display:flex;justify-content:space-between;gap:8px;margin-top:8px}.direction{text-align:center;padding:4px}#arrow{font-size:62px;line-height:1;color:#38bdf8}#direction{font-size:24px;font-weight:bold;margin:4px}#status{color:#a5b4fc;min-height:20px;overflow-wrap:anywhere}.metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px;margin:8px 0}.metric{background:#0b1627;border-radius:8px;padding:8px}.metric b{display:block;font-size:19px;margin-top:5px;font-variant-numeric:tabular-nums}.bar{height:6px;background:#334155;border-radius:5px;overflow:hidden;margin:5px 0 9px}.bar i{display:block;height:100%;background:#38bdf8;width:0}.buttons{display:flex;gap:6px}button{flex:1;background:#233a54;color:white;border:1px solid #47617c;border-radius:7px;padding:9px;cursor:pointer;font-size:12px}.good{color:#4ade80}.bad{color:#fb7185}@media(max-width:700px){body{padding:7px;font-size:12px}.layout{grid-template-columns:1fr;gap:7px}.panel{padding:8px}img{max-height:35vh}#arrow{font-size:35px}#direction{font-size:19px}.direction{display:flex;align-items:center;justify-content:center;gap:10px;flex-wrap:wrap}.metrics{grid-template-columns:repeat(3,1fr);gap:4px}.metric{padding:5px}.metric b{font-size:15px}h1{font-size:15px}.foot{font-size:11px}#status{font-size:11px}}
</style></head><body><header><h1>GC2145 / CNN V9 FSM</h1><small id="net">Đang kết nối</small></header><main class="layout"><section class="panel"><div class="video"><img id="cam" alt="Camera"></div><div class="foot"><span id="camstate">Chờ ảnh</span><span><b id="fps">--</b> FPS web · <b id="frames">0</b> ảnh</span></div></section><section class="panel"><div class="direction"><div id="arrow">■</div><div id="direction">CHỜ CNN</div></div><div id="status">--</div><div class="metrics"><div class="metric"><small>Heading</small><b id="heading">--</b></div><div class="metric"><small>Offset</small><b id="offset">--</b></div><div class="metric"><small>Line</small><b id="line">--</b></div><div class="metric"><small>Confidence</small><b id="confidence">--</b></div><div class="metric"><small>AI tổng (ms)</small><b id="aitime">--</b></div><div class="metric"><small>Tuổi AI (ms)</small><b id="age">--</b></div><div class="metric"><small>CNN dự đoán</small><b id="turn">--</b></div><div class="metric"><small>Steer</small><b id="steer">--</b></div><div class="metric"><small>Xung cua</small><b id="steps">--</b></div></div><small>Độ tin cậy CNN</small><div class="bar"><i id="confbar"></i></div><div class="buttons"><button onclick="config('reverse')" id="rev">Đảo hướng: TẮT</button><button onclick="config('mirror')" id="mir">Lật ảnh: TẮT</button></div><small>Hướng hiển thị là lệnh gửi, không phải phản hồi động cơ.</small></section></main><script>
const $=id=>document.getElementById(id),cam=$('cam');let frames=0,prev=0,t0=performance.now(),lastStatus=0,url=null,busy=false;const sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function get(path){const ac=new AbortController(),timer=setTimeout(()=>ac.abort(),3500);try{const r=await fetch(path,{cache:'no-store',signal:ac.signal});if(!r.ok)throw Error(r.status);return path==='/status'?await r.json():await r.blob()}finally{clearTimeout(timer)}}
function show(d){$('net').textContent='Kết nối';$('net').className='good';for(const k of ['heading','offset','steer'])$(k).textContent=Number(d[k]).toFixed(3);$('line').textContent=d.line?'OK':'LOST';$('line').className=d.line?'good':'bad';$('confidence').textContent=Math.round(d.confidence*100)+'%';$('confbar').style.width=Math.max(0,Math.min(100,d.confidence*100))+'%';$('aitime').textContent=d.aiTime;$('age').textContent=d.age;$('turn').textContent=['TRÁI','THẲNG','PHẢI'][d.turn]||'--';$('steps').textContent=d.steps;$('status').textContent=d.status;$('rev').textContent='Đảo hướng: '+(d.reverse?'BẬT':'TẮT');$('mir').textContent='Lật ảnh: '+(d.mirror?'BẬT':'TẮT');let active=d.ready&&d.age<1000&&/^(TRACK|CORNER)/.test(d.status);$('arrow').textContent=!active?'■':d.commandDir<0?'↶':d.commandDir>0?'↷':'↑';$('direction').textContent=!active?'DỪNG / CHỜ':d.commandDir<0?'RẼ TRÁI':d.commandDir>0?'RẼ PHẢI':'ĐI THẲNG';$('direction').className=active?'good':'bad'}
async function config(k){if(busy)return;busy=true;try{await get('/'+k);lastStatus=0}catch(e){}finally{busy=false}}
async function loop(){while(true){if(document.hidden||busy){await sleep(150);continue}try{if(performance.now()-lastStatus>=500){show(await get('/status'));lastStatus=performance.now()}const b=await get('/capture');const u=URL.createObjectURL(b);if(url)URL.revokeObjectURL(url);url=u;cam.src=u;frames++;$('frames').textContent=frames;$('camstate').textContent='Camera trực tuyến';$('camstate').className='good';let t=performance.now();if(t-t0>=1000){$('fps').textContent=((frames-prev)*1000/(t-t0)).toFixed(1);prev=frames;t0=t}await sleep(80)}catch(e){$('net').textContent='Mất kết nối / ảnh lỗi';$('net').className='bad';$('camstate').textContent='Đang thử lại';$('fps').textContent='--';$('arrow').textContent='?';$('direction').textContent='CHƯA CÓ DỮ LIỆU';lastStatus=0;await sleep(500)}}}loop();
</script></body></html>
)HTML";
void sendCapture() {
  if (!camReady) {
    web.send(503, "text/plain", "CAMERA NOT READY");
    return;
  }

  camera_fb_t* fb = esp_camera_fb_get();
  if (!fb) {
    MotorUART.println("STOP");
    web.send(503, "text/plain", "CAMERA ERROR");
    return;
  }

  uint8_t* jpg = nullptr;
  size_t jpgLen = 0;
  bool ok = false;
  if (fb->format == PIXFORMAT_RGB565 && fb->width == IMG_W &&
      fb->height == IMG_H && fb->len == IMG_W * IMG_H * 2) {
    uint8_t* small = webSmall;
    if (small) {
      for (int y = 0; y < 240; ++y) {
        for (int x = 0; x < 320; ++x) {
          size_t src = ((size_t)(2*y) * IMG_W + 2*x) * 2;
          size_t dst = ((size_t)y * 320 + x) * 2;
          small[dst] = fb->buf[src];
          small[dst+1] = fb->buf[src+1];
        }
      }
      ok = fmt2jpg(small, 320 * 240 * 2, 320, 240, PIXFORMAT_RGB565, 55, &jpg, &jpgLen);

    }
  }
  esp_camera_fb_return(fb);

  if (!ok || !jpg || !jpgLen) {
    free(jpg);
    web.send(503, "text/plain", "JPEG ENCODE ERROR");
    return;
  }

  web.sendHeader("Cache-Control", "no-store");
  web.sendHeader("Connection", "close");
  web.setContentLength(jpgLen);
  web.send(200, "image/jpeg", "");
  WiFiClient client = web.client();
  size_t sent = 0;
  unsigned long lastProgress = millis();
  while (sent < jpgLen && client.connected()) {
    size_t n = client.write(jpg + sent, jpgLen - sent);
    if (n > 0) {
      sent += n;
      lastProgress = millis();
    } else {
      if (millis() - lastProgress > 1000) break;
      delay(1);
    }
  }
  free(jpg);
  if (sent == jpgLen) frameCount++;
}

void setup() {
  Serial.begin(115200);
  MotorUART.begin(115200, SERIAL_8N1, -1, MOTOR_UART_TX);
  MotorUART.println("STOP");
  delay(1000);

  Serial.println();
  Serial.println("ESP32-S3 GC2145 RGB565 + CNN V9");

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);

  WiFi.begin(ssid, pass);

  Serial.print("CONNECTING WIFI");

  unsigned long wifiStart = millis();

  while (WiFi.status() != WL_CONNECTED) {
    delay(300);
    Serial.print(".");

    if (millis() - wifiStart > 15000) {
      Serial.println();
      Serial.println("WIFI CONNECTION FAILED");
      break;
    }
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println();
    Serial.print("WEB: http://");
    Serial.println(WiFi.localIP());
  }

  camReady = initCam();

  if (!camReady) {
    status = "CAMERA INIT ERROR";
  } else {
    Serial.println("CAMERA READY: RGB565 VGA 640x480");
    Serial.println("XCLK: 20 MHz | FB: 1 | WEB JPEG: 75");

    webSmall = (uint8_t*)heap_caps_malloc(320 * 240 * 2, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    rgbBuffer = (uint8_t*)heap_caps_malloc(
      IMG_W * IMG_H * 3,
      MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
    );

    if (!rgbBuffer) {
      status = "RGB MEMORY ERROR";
    } else {
      ready = initModel();
      status = ready ? "CNN V9 READY" : "MODEL ERROR";
    }
  }

  web.on("/", HTTP_GET, []() {
    web.send_P(200, "text/html", PAGE);
  });

  web.on("/capture", HTTP_GET, sendCapture);

  web.on("/status", HTTP_GET, []() {
    String j = "{";

    j += "\"commandDir\":"; j += String(commandDir);
    j += ",\"steps\":"; j += String(turnSteps);
    j += ",\"ready\":";
    j += ready ? "true" : "false";

    j += ",\"heading\":"; j += String(heading, 4);
    j += ",\"offset\":"; j += String(offset, 4);
    j += ",\"confidence\":"; j += String(confidence, 4);
    j += ",\"turn\":"; j += String(turn);
    j += ",\"line\":"; j += lineFound ? "true" : "false";
    j += ",\"raw\":";
    j += String(rawSteer, 4);

    j += ",\"steer\":";
    j += String(steer, 4);

    j += ",\"smooth\":";
    j += String(smoothSteer, 4);

    j += ",\"aiTime\":";
    j += String(inferenceMs);

    j += ",\"age\":";
    j += String(lastPredict == 0 ? 999999UL : millis() - lastPredict);

    j += ",\"reverse\":";
    j += reverseSteer ? "true" : "false";

    j += ",\"mirror\":";
    j += mirrorCamera ? "true" : "false";

    j += ",\"frames\":";
    j += String(frameCount);

    j += ",\"aiCount\":";
    j += String(aiCount);

    j += ",\"status\":\"";
    j += status;
    j += "\"}";

    web.send(200, "application/json", j);
  });

  web.on("/reverse", HTTP_GET, []() {
    haltDrive("CONFIG CHANGE"); resetTurn();
    reverseSteer = !reverseSteer;

    steer = reverseSteer ? -rawSteer : rawSteer;
    smoothSteer = steer;

    web.send(
      200,
      "text/plain",
      reverseSteer ? "REVERSED" : "NORMAL"
    );
  });
web.on("/mirror", HTTP_GET, []() {
    haltDrive("CONFIG CHANGE"); resetTurn();
    mirrorCamera = !mirrorCamera;

    sensor_t* s = esp_camera_sensor_get();

    if (s) {
      s->set_hmirror(s, mirrorCamera ? 1 : 0);
    }

    web.send(
      200,
      "text/plain",
      mirrorCamera ? "MIRROR ON" : "MIRROR OFF"
    );
  });

  web.begin();

  Serial.println("WEB SERVER READY");
}

void loop() {
  web.handleClient();

  static unsigned long lastAI = 0;

  if (
    ready &&
    camReady &&
    millis() - lastAI >= 200
  ) {
    lastAI = millis();

    camera_fb_t* fb = esp_camera_fb_get();

    if (fb) {
      predict(fb);
      esp_camera_fb_return(fb);
    } else {
      lineFound = false; confidence = 0; resetTurn(); haltDrive("CAPTURE ERROR");
    }
  }

  delay(1);
}
