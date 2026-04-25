import cv2
from scipy.signal import butter,lfilter
import numpy as n





print("HeartLens Starting...")
cam=cv2.VideoCapture(0,cv2.CAP_DSHOW)

cam.set(cv2.CAP_PROP_FRAME_WIDTH,640)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT,480)

dboard_w,dboard_h=640,400





f_cascade=cv2.CascadeClassifier(
    cv2.data.haarcascades+'haarcascade_frontalface_default.xml'
)
signal=[]
bp_values=[]
def bp_filter(d,l,h,f):
    b,a=butter(1,[l/(f/2),h/(f/2)],btype='band')
    return lfilter(d,b,a)

fp=30


while True:
   

    
    ret,frame=cam.read()

    if not ret or frame is None:
        print("Skipping bad frame")
        continue


    if len(frame.shape)!=3:
        print("Invalid frame format")
        continue

    dboard=n.zeros((dboard_h,dboard_w,3),dtype=n.uint8)
    dboard[:]=(20,20,20)

    cv2.rectangle(dboard,(0,0),(640,40),(30,30,30),-1)
    cv2.putText(dboard,"HeartLens AI - Contactlens Heart Monitor",(10,28),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)

    cv2.rectangle(dboard,(10,50),(330,300),(50,50,50),-1)
    cv2.rectangle(dboard,(10,50),(330,300),(0,255,255),3)

    cv2.rectangle(dboard,(340,50),(630,300),(40,40,40),-1)
    cv2.rectangle(dboard,(340,50),(630,300),(0,255,255),2)

    cv2.putText(dboard,"HEART RATE",(350,90),cv2.FONT_HERSHEY_SIMPLEX,0.6,(200,200,200),2)

    f_small=cv2.resize(frame,(300,220))
    x_start=20
    y_start=65
    dboard[y_start:y_start+220,x_start:x_start+300]=f_small
    

    try:
        g=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    except Exception as e:
        print("Conversion error",e)
        continue


    faces=f_cascade.detectMultiScale(
        g,scaleFactor=1.3,minNeighbors=5
    )
    scale_x=300/frame.shape[1]
    scale_y=220/frame.shape[0]

    for (x,y,w,h) in faces:

        sx=int(x*scale_x)+x_start
        sy=int(y*scale_y)+y_start
        sw=int(w*scale_x)
        sh=int(h*scale_y)
        cv2.rectangle(dboard,(sx,sy),(sx+sw,sy+sh),(0,255,0),2)
        cv2.rectangle(dboard,(sx,sy),(sx+sw,sy+sh//3),(255,0,0),2)

        froi=frame[y+h//5:y+h//3,x+w//3:x+2*w//3]

        if froi.size==0:
            continue

        

        gr=n.mean(froi[:,:,1])

        signal.append(gr)
        if len(signal)>450:
            signal.pop(0)

        print(signal)

        if len(signal)>200:
         

            data=n.array(signal)
            data=data-n.mean(data)

            data=data*n.hamming(len(data))

            fft=n.fft.fft(data)
            freq=n.fft.fftfreq(len(data),d=1.0/fp)

            freq=freq[:len(freq)//2]
            fft=n.abs(fft[:len(fft)//2])

            idx=n.where((freq>=1.0)&(freq<=2.0))

            if len(idx[0])>0:
                p_freq=freq[idx][n.argmax(fft[idx])]
                bp=p_freq*60

                if 60<bp<120:
                    bp_values.append(bp)

            

                if len(bp_values)>30:
                    bp_values.pop(0)

                if len(bp_values)>0:    
                    average_bp=sum(bp_values)/len(bp_values)

                    if average_bp<60:
                        sts="Low"
                        color=(255,0,0)

                    elif average_bp>100:
                        sts="High"
                        color=(0,0,255)

                    else:
                        sts="Normal"
                        color=(0,255,0)

                  

                 

                    cv2.putText(dboard,f"{int(average_bp)} BPM",(350,150),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

                    cv2.putText(dboard,f"Status: {sts}",(350,200),cv2.FONT_HERSHEY_SIMPLEX,0.7,color,2)

                else:
                    cv2.putText(dboard,"BPM: Calculating...",(350,150),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),3)
                    

    cv2.imshow("HeartLens-Camera",dboard)


    if cv2.waitKey(1)==27:
        break

cam.release()
cv2.destroyAllWindows()