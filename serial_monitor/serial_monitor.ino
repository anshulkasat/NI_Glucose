#include <Wire.h>
#include <math.h>
#include <BH1750.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include "SparkFun_ISM330DHCX.h"
#include "SparkFun_MMC5983MA_Arduino_Library.h"

#define ONE_WIRE_BUS 4
#define I2C_SDA 21
#define I2C_SCL 22

#define MAX86916_ADDR 0x57
#define REG_FIFO_WR_PTR 0x04
#define REG_FIFO_OVF_CNT 0x05
#define REG_FIFO_RD_PTR 0x06
#define REG_FIFO_DATA 0x07
#define REG_FIFO_CFG 0x08
#define REG_MODE_CFG1 0x09
#define REG_MODE_CFG2 0x0A
#define REG_LED1_PA 0x0C
#define REG_LED2_PA 0x0D
#define REG_LED3_PA 0x0E
#define REG_LED4_PA 0x0F
#define REG_LED_RANGE 0x11
#define REG_LED_SEQ1 0x13
#define REG_LED_SEQ2 0x14
#define REG_PART_ID 0xFF

#define MODE_SPO2_2LED 0x03
#define MODE_RESET 0x40
#define CFG2_100SPS_411US 0b01100111
#define LED_PA_IR 0x7F
#define LED_PA_RED 0x7F
#define LED_PA_GREEN 0x00
#define LED_PA_BLUE 0x00
#define LED_RANGE_50MA 0x00
#define FIFO_CFG_VAL 0b00010000
#define LED_SEQ1_VAL 0x21
#define LED_SEQ2_VAL 0x00

#define RING_SIZE 400
#define WARMUP_SAMPLES 200
#define HR_STARTUP_ESTIMATES 65
#define HR_STARTUP_BUF 20

BH1750 lightMeter;
OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature ds18b20(&oneWire);
SparkFun_ISM330DHCX imu;
SFE_MMC5983MA mag;

bool hasMAX=false, hasBH=false, hasDS=false, hasIMU=false, hasMAG=false;

struct SensorData {
  uint32_t irRaw=0, redRaw=0, greenRaw=0, blueRaw=0;
  int heartRate=0, spo2=0;
  float tempC=0, lux=0;
  float ax=0, ay=0, az=0, gx=0, gy=0, gz=0, mx=0, my=0, mz=0, heading=0;
} data;

uint32_t irRing[RING_SIZE], redRing[RING_SIZE];
float filtRing[RING_SIZE];
int ringHead=0, filtHead=0;

struct Biquad { float b0,b1,b2,a1,a2,w1,w2; };
static Biquad bpStage[2] = {
  {0.0104324134f,0.0208648267f,0.0104324134f,-1.7178445866f,0.7634885626f,0,0},
  {1.0f,-2.0f,1.0f,-1.9585309427f,0.9597079331f,0,0}
};

static float hrSmoothed=0.0f;
static int newSamplesSinceCalc=0, warmupCount=0, hrEstimateCount=0, hrStartupBufLen=0;
static float hrStartupBuf[HR_STARTUP_BUF];
static unsigned long lastMaxSampleMs=0;
static unsigned long lastMaxRetry=0;

bool maxWriteReg(uint8_t reg, uint8_t val){ Wire.beginTransmission(MAX86916_ADDR); Wire.write(reg); Wire.write(val); return Wire.endTransmission()==0; }
uint8_t maxReadReg(uint8_t reg){ Wire.beginTransmission(MAX86916_ADDR); Wire.write(reg); Wire.endTransmission(false); Wire.requestFrom((uint8_t)MAX86916_ADDR,(uint8_t)1); return Wire.available()?Wire.read():0xFF; }
int maxReadFIFO(uint8_t* buf,int maxBytes){
  uint8_t wrPtr=maxReadReg(REG_FIFO_WR_PTR)&0x1F, rdPtr=maxReadReg(REG_FIFO_RD_PTR)&0x1F;
  int numSamples=(wrPtr-rdPtr+32)%32; if(numSamples==0) return 0;
  int bytesToRead=min(numSamples*12,maxBytes);
  Wire.beginTransmission(MAX86916_ADDR); Wire.write(REG_FIFO_DATA); Wire.endTransmission(false);
  Wire.requestFrom((uint8_t)MAX86916_ADDR,(uint8_t)bytesToRead);
  int i=0; while(Wire.available() && i<bytesToRead) buf[i++]=Wire.read();
  return i;
}

static inline float biquadProcess(Biquad& s, float x){ float w=x-s.a1*s.w1-s.a2*s.w2; float y=s.b0*w+s.b1*s.w1+s.b2*s.w2; s.w2=s.w1; s.w1=w; return y; }
static inline float bpFilter(float x){ return biquadProcess(bpStage[1], biquadProcess(bpStage[0], x)); }
static float medianOf(float* arr,int n){ float tmp[20]; int cnt=n<20?n:20; for(int i=0;i<cnt;i++) tmp[i]=arr[i]; for(int i=1;i<cnt;i++){ float k=tmp[i]; int j=i-1; while(j>=0&&tmp[j]>k){ tmp[j+1]=tmp[j]; j--; } tmp[j+1]=k; } return tmp[cnt/2]; }

void resetPPGState(){ bpStage[0].w1=bpStage[0].w2=bpStage[1].w1=bpStage[1].w2=0; memset(filtRing,0,sizeof(filtRing)); filtHead=ringHead=0; hrSmoothed=0; newSamplesSinceCalc=0; warmupCount=0; hrEstimateCount=0; hrStartupBufLen=0; data.heartRate=0; data.spo2=0; }

void calcHRSpO2(){
  if(ringHead<RING_SIZE) return;
  float irMean=0, redMean=0;
  for(int i=0;i<RING_SIZE;i++){ irMean+=irRing[i]; redMean+=redRing[i]; }
  irMean/=RING_SIZE; redMean/=RING_SIZE;
  if(irMean<5000.0f){ resetPPGState(); return; }
  float irRMS=0, redRMS=0;
  for(int i=0;i<RING_SIZE;i++){ float di=irRing[i]-irMean, dr=redRing[i]-redMean; irRMS+=di*di; redRMS+=dr*dr; }
  irRMS=sqrtf(irRMS/RING_SIZE); redRMS=sqrtf(redRMS/RING_SIZE);
  if(irRMS<10.0f){ resetPPGState(); return; }
  if(warmupCount<WARMUP_SAMPLES) return;
  float R=(redRMS/redMean)/(irRMS/irMean);
  data.spo2=constrain((int)(-45.06f*R*R+30.354f*R+94.845f),80,100);
  float fRMS=0; for(int i=0;i<RING_SIZE;i++) fRMS+=filtRing[i]*filtRing[i]; fRMS=sqrtf(fRMS/RING_SIZE);
  float threshold=fRMS*0.50f; if(threshold<20.0f) return;
  const int MIN_PEAK_GAP=33; int peakPos[20], peakCount=0, lastPeak=-MIN_PEAK_GAP-1; bool inPeak=false; float peakVal=-1e9f; int peakAt=0;
  for(int k=1;k<RING_SIZE-1;k++){ int idx=(filtHead+k)%RING_SIZE; float v=filtRing[idx]; if(v>threshold){ if(!inPeak){inPeak=true; peakVal=v; peakAt=k;} else if(v>peakVal){peakVal=v; peakAt=k;} } else if(inPeak){ if((peakAt-lastPeak)>=MIN_PEAK_GAP && peakCount<20){ peakPos[peakCount++]=peakAt; lastPeak=peakAt; } inPeak=false; peakVal=-1e9f; } }
  if(peakCount<2) return;
  float bpms[20]; int bpmCount=0;
  for(int i=1;i<peakCount && bpmCount<20;i++){ int interval=peakPos[i]-peakPos[i-1]; if(interval>0){ float bpm=6000.0f/(float)interval; if(bpm>=30.0f && bpm<=240.0f) bpms[bpmCount++]=bpm; } }
  if(bpmCount==0) return;
  float med=medianOf(bpms,bpmCount), dev[20]; for(int i=0;i<bpmCount;i++) dev[i]=fabsf(bpms[i]-med); float mad=medianOf(dev,bpmCount)*1.4826f; if(mad<5.0f) mad=5.0f; float limit=2.5f*mad; float clean[20]; int cn=0; for(int i=0;i<bpmCount;i++) if(fabsf(bpms[i]-med)<=limit) clean[cn++]=bpms[i]; if(cn>0){ for(int i=0;i<cn;i++) bpms[i]=clean[i]; bpmCount=cn; }
  float rawBPM=medianOf(bpms,bpmCount);
  if(hrSmoothed>0.0f && fabsf(rawBPM-hrSmoothed)>60.0f) return;
  if(rawBPM>170.0f && hrSmoothed>0.0f && hrSmoothed<140.0f) return;
  hrEstimateCount++;
  if(hrEstimateCount<=HR_STARTUP_ESTIMATES){
    if(hrEstimateCount%3==0 && hrStartupBufLen<HR_STARTUP_BUF) hrStartupBuf[hrStartupBufLen++]=rawBPM;
    if(hrEstimateCount==HR_STARTUP_ESTIMATES && hrStartupBufLen>=3){
      float buf[HR_STARTUP_BUF]; int n=hrStartupBufLen; for(int i=0;i<n;i++) buf[i]=hrStartupBuf[i];
      for(int i=1;i<n;i++){ float key=buf[i]; int j=i-1; while(j>=0&&buf[j]>key){ buf[j+1]=buf[j]; j--; } buf[j+1]=key; }
      int trimStart=1, trimEnd=n-1, trimN=trimEnd-trimStart; hrSmoothed=(trimN>=1)?buf[trimStart+trimN/2]:buf[n/2]; data.heartRate=(int)(hrSmoothed+0.5f);
    }
    return;
  }
  hrSmoothed=0.75f*hrSmoothed+0.25f*rawBPM;
  data.heartRate=(int)(hrSmoothed+0.5f);
}

bool initMAX86916(){
  uint8_t partID=maxReadReg(REG_PART_ID);
  Serial.printf("[MAX86916] Part ID = 0x%02X (expect 0x2B)\n", partID);
  if(partID!=0x2B) return false;
  maxWriteReg(REG_MODE_CFG1, MODE_RESET); delay(100);
  maxWriteReg(REG_FIFO_WR_PTR,0); maxWriteReg(REG_FIFO_OVF_CNT,0); maxWriteReg(REG_FIFO_RD_PTR,0);
  maxWriteReg(REG_FIFO_CFG,FIFO_CFG_VAL);
  maxWriteReg(REG_MODE_CFG1,MODE_SPO2_2LED);
  maxWriteReg(REG_MODE_CFG2,CFG2_100SPS_411US);
  maxWriteReg(REG_LED_RANGE,LED_RANGE_50MA);
  maxWriteReg(REG_LED1_PA,LED_PA_IR); maxWriteReg(REG_LED2_PA,LED_PA_RED); maxWriteReg(REG_LED3_PA,LED_PA_GREEN); maxWriteReg(REG_LED4_PA,LED_PA_BLUE);
  maxWriteReg(REG_LED_SEQ1,LED_SEQ1_VAL); maxWriteReg(REG_LED_SEQ2,LED_SEQ2_VAL);
  lastMaxSampleMs = millis();
  return true;
}

bool readMAX(){
  uint8_t buf[12*8]; int got=maxReadFIFO(buf,sizeof(buf)); if(got<12) return false;
  int numSamples=got/12;
  bool sawSample = false;
  for(int s=0;s<numSamples;s++){
    int base=s*12;
    uint32_t ir=((uint32_t)(buf[base+0]&0x03)<<16)|((uint32_t)buf[base+1]<<8)|buf[base+2];
    uint32_t red=((uint32_t)(buf[base+3]&0x03)<<16)|((uint32_t)buf[base+4]<<8)|buf[base+5];
    uint32_t grn=((uint32_t)(buf[base+6]&0x03)<<16)|((uint32_t)buf[base+7]<<8)|buf[base+8];
    uint32_t blu=((uint32_t)(buf[base+9]&0x03)<<16)|((uint32_t)buf[base+10]<<8)|buf[base+11];
    irRing[ringHead%RING_SIZE]=ir; redRing[ringHead%RING_SIZE]=red; ringHead++;
    float filtered=bpFilter((float)ir); filtRing[filtHead]=filtered; filtHead=(filtHead+1)%RING_SIZE;
    data.irRaw=ir; data.redRaw=red; data.greenRaw=grn; data.blueRaw=blu;
    static uint32_t sampleIdx=0;
    Serial.printf("$PPG,%u,%u,%u,%u,%u,%d,%d,%.2f\n", sampleIdx++, red, ir, grn, blu, data.heartRate, data.spo2, data.tempC);
    if(warmupCount<WARMUP_SAMPLES) warmupCount++;
    newSamplesSinceCalc++;
    sawSample = true;
  }
  if(newSamplesSinceCalc>=10){ newSamplesSinceCalc=0; calcHRSpO2(); }
  if(sawSample) lastMaxSampleMs = millis();
  return sawSample;
}

void readDS18B20(){ ds18b20.requestTemperatures(); float t=ds18b20.getTempCByIndex(0); if(t!=DEVICE_DISCONNECTED_C && t>-50.0f) data.tempC=t; }
void readBH1750(){ float l=lightMeter.readLightLevel(); if(l>=0) data.lux=l; }
void readIMU(){ sfe_ism_data_t a,g; if(imu.getAccel(&a)){ data.ax=a.xData; data.ay=a.yData; data.az=a.zData; } if(imu.getGyro(&g)){ data.gx=g.xData; data.gy=g.yData; data.gz=g.zData; } }
void readMag(){ uint32_t rx=0,ry=0,rz=0; mag.getMeasurementXYZ(&rx,&ry,&rz); const float S=1600.0f/262144.0f; data.mx=((int32_t)rx-131072)*S; data.my=((int32_t)ry-131072)*S; data.mz=((int32_t)rz-131072)*S; data.heading=atan2f(data.my,data.mx)*(180.0f/PI); if(data.heading<0) data.heading+=360.0f; }

void setup(){
  Serial.begin(115200);
  delay(1000);
  Serial.println("\n\n========================================");
  Serial.println("  ESP32 Sensor Hub  v7  [Serial Only]");
  Serial.println("========================================");
  Wire.begin(I2C_SDA, I2C_SCL);
  Wire.setClock(400000);
  Serial.println("[I2C] Scanning...");
  int found=0;
  for(byte a=8;a<127;a++){ Wire.beginTransmission(a); if(Wire.endTransmission()==0){ Serial.printf("  0x%02X\n", a); found++; } }
  Serial.printf("[I2C] %d device(s) found\n", found);
  hasMAX=initMAX86916();
  if(hasMAX) resetPPGState();
  Serial.printf("[MAX86916] %s\n", hasMAX?"OK":"NOT FOUND");
  hasBH=lightMeter.begin(BH1750::CONTINUOUS_HIGH_RES_MODE); Serial.printf("[BH1750]     %s\n", hasBH?"OK":"NOT FOUND");
  ds18b20.begin(); hasDS=ds18b20.getDeviceCount()>0; Serial.printf("[DS18B20]    %s\n", hasDS?"OK":"NOT FOUND - check GPIO4 + 4.7k pullup");
  hasIMU=imu.begin(); if(hasIMU){ imu.setAccelDataRate(ISM_XL_ODR_104Hz); imu.setAccelFullScale(ISM_4g); imu.setGyroDataRate(ISM_GY_ODR_104Hz); imu.setGyroFullScale(ISM_500dps); }
  Serial.printf("[ISM330DHCX] %s\n", hasIMU?"OK":"NOT FOUND");
  hasMAG=mag.begin(); if(hasMAG){ mag.softReset(); mag.setFilterBandwidth(400); mag.setContinuousModeFrequency(100); mag.enableAutomaticSetReset(); mag.enableContinuousMode(); }
  Serial.printf("[MMC5983MA]  %s\n", hasMAG?"OK":"NOT FOUND");
  Serial.println("========================================");
  Serial.println("  Open Serial Monitor at 115200 baud");
  Serial.println("  Stream format: $PPG,sample,red,ir,green,blue,hr,spo2,tempC");
  Serial.println("========================================\n");
}

void loop(){
  static unsigned long lastRead=0, lastPrint=0, lastSlow=0;

  if((!hasMAX || (millis()-lastMaxSampleMs > 1500)) && millis()-lastMaxRetry>=2000){
    lastMaxRetry=millis();
    Serial.println("[MAX86916] Retrying init...");
    hasMAX=initMAX86916();
    if(hasMAX){
      resetPPGState();
      Serial.println("[MAX86916] OK");
      lastMaxSampleMs = millis();
    }
  }

  if(hasMAX && millis()-lastRead>=50){ lastRead=millis(); readMAX(); }
  if(millis()-lastSlow>=1000){
    lastSlow=millis();
    if(hasDS) readDS18B20();
    if(hasBH) readBH1750();
    if(hasIMU) readIMU();
    if(hasMAG) readMag();
  }
  if(hasMAX && millis()-lastMaxSampleMs > 1500){
    Serial.println("[MAX86916] No samples detected recently; forcing reinit...");
    hasMAX = false;
  }
  if(millis()-lastPrint>=2000){
    lastPrint=millis();
    Serial.printf("# [DATA] IR:%6u Red:%6u Green:%6u Blue:%6u HR:%3d bpm SpO2:%2d%% Temp:%.1fC Lux:%.0f Heading:%.1f\n",
      data.irRaw, data.redRaw, data.greenRaw, data.blueRaw, data.heartRate, data.spo2, data.tempC, data.lux, data.heading);
  }
}
