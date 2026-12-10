#include <Arduino.h>

#define ENA 26
#define IN1 33
#define IN2 32

#define ENB 25
#define IN3 16
#define IN4 13

HardwareSerial CNNSerial(2);

char buf[80];

size_t used = 0;

bool overflow = false;
bool active = false;
bool ready = false;

unsigned long started = 0;
unsigned long duration = 0;
unsigned long stopped = 0;

void stopMotor() {
  if (ready) {
    ledcWrite(ENA, 0);
    ledcWrite(ENB, 0);
  }

  digitalWrite(IN1, LOW);
  digitalWrite(IN2, LOW);

  digitalWrite(IN3, LOW);
  digitalWrite(IN4, LOW);

  active = false;
  stopped = millis();
}

void updateMotor() {
  if (active && millis() - started >= duration) {
    stopMotor();
  }
}

void command() {
  if (!strcmp(buf, "STOP")) {
    stopMotor();
    return;
  }

  int l, r, ms;
  char extra;

  if (
    sscanf(
      buf,
      "STEP,%d,%d,%d %c",
      &l, &r, &ms, &extra
    ) != 3 ||

    l < -200 || l > 200 ||
    r < -200 || r > 200 ||
    ms < 20 || ms > 90
  ) {
    stopMotor();
    return;
  }

  if (!ready ||
      active ||
      millis() - stopped < 40) {
    return;
  }

  digitalWrite(IN1, l < 0);
  digitalWrite(IN2, l > 0);

  digitalWrite(IN3, r > 0);
  digitalWrite(IN4, r < 0);

  started = millis();
  duration = ms;
  active = true;

  ledcWrite(ENA, abs(l));
  ledcWrite(ENB, abs(r));

  Serial.printf(
    "STEP L=%d R=%d TIME=%d\n",
    l, r, ms
  );
}

void setup() {
  Serial.begin(115200);

  int pins[] = {
    ENA, ENB,
    IN1, IN2,
    IN3, IN4
  };

  for (int p : pins) {
    pinMode(p, OUTPUT);
    digitalWrite(p, LOW);
  }

  bool a = ledcAttach(ENA, 1000, 8);
  bool b = ledcAttach(ENB, 1000, 8);

  ready = a && b;

  if (a) ledcWrite(ENA, 0);
  if (b) ledcWrite(ENB, 0);

  stopMotor();

  CNNSerial.begin(
    115200,
    SERIAL_8N1,
    27,
    17
  );

  Serial.println(
    ready
    ? "V9 FSM MOTOR READY"
    : "PWM ERROR"
  );
}

void loop() {
  updateMotor();

  while (CNNSerial.available()) {

    updateMotor();

    char c = CNNSerial.read();

    if (c == '\n') {

      if (!overflow) {
        buf[used] = 0;
        command();
      }

      used = 0;
      overflow = false;

    } else if (c != '\r' && !overflow) {

      if (used < sizeof(buf) - 1) {
        buf[used++] = c;
      } else {
        overflow = true;
        stopMotor();
      }
    }
  }

  delay(1);
}