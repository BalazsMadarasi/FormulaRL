// A single VP8 video track with one-second, keyframe-aligned WebM clusters.
// Timecodes are milliseconds. Frame timestamps come from the sample index.
function bytes(n: number) {
  const size = n < 256 ? 1 : n < 65536 ? 2 : n < 16777216 ? 3 : 4;
  return Uint8Array.from({length:size}, (_,i)=>n >>> ((size-i-1)*8));
}

function element(id:number, data:Blob | Uint8Array<ArrayBuffer> | number | string):Blob {
  const body = new Blob([typeof data==='number'? bytes(data):data]);
  if (body.size >= 0x0fffffff) throw Error('WebM element too large');
  return new Blob([bytes(id),bytes(0x10000000+body.size),body]);
}

export async function video(canvas:HTMLCanvasElement, fps:number, frames:number,
                            draw:(frame:number)=>Promise<void>) {
  if (!window.VideoEncoder) throw Error('Offline encoding requires WebCodecs on localhost.');
  const {width,height} = canvas;
  const config:VideoEncoderConfig = {codec:'vp8',width,height,framerate:fps,
    bitrate:Math.round(width*height*fps*.16),latencyMode:'realtime'};
  if (!(await VideoEncoder.isConfigSupported(config)).supported) throw Error('VP8 unavailable at this size.');
  const clusters:Blob[]=[];
  let blocks:Blob[]=[],base=0, count=0;
  let failure:Error | undefined;
  const encoder = new VideoEncoder({
    error:err=>{ failure=err; },
    output:chunk=>{
      const ms = Math.round(chunk.timestamp/1000);
      if (chunk.type==='key') {
        if(blocks.length) clusters.push(element(0x1f43b675,new Blob(blocks)));
        base=ms;
        blocks=[element(0xe7,base)];
      }
      const payload = new Uint8Array(chunk.byteLength);
      chunk.copyTo(payload);
      const offset=ms-base;
      blocks.push(element(0xa3,new Blob([new Uint8Array([0x81,offset>>8,offset,chunk.type==='key'?128:0]),payload])));
      count++;
    },
  });
  try {
    encoder.configure(config);
    for(let i=0;i<frames;i++) {
      if(failure) throw failure;
      await draw(i);
      const frame=new VideoFrame(canvas,{timestamp:Math.round(i*1e6/fps),duration:Math.round(1e6/fps)});
      try { encoder.encode(frame,{keyFrame:i%fps===0}); } finally { frame.close(); }
      if(encoder.encodeQueueSize>5) await encoder.flush();
    }
    await encoder.flush();
    if(failure) throw failure;
    if(count!==frames) throw Error('Incomplete video. Reduce capture resolution.');
  } finally { if(encoder.state!=='closed') encoder.close(); }
  clusters.push(element(0x1f43b675,new Blob(blocks)));
  const header = element(0x1a45dfa3,new Blob([element(0x4286,1),element(0x42f7,1),
    element(0x42f2,4),element(0x42f3,8),element(0x4282,'webm'),element(0x4287,2),element(0x4285,2)]));
  const duration=new DataView(new ArrayBuffer(8));
  duration.setFloat64(0,frames*1000/fps);
  const info=element(0x1549a966,new Blob([element(0x2ad7b1,1000000),element(0x4d80,'FormulaRL'),
    element(0x5741,'FormulaRL'),element(0x4489,new Blob([duration]))]));
  const dimensions=element(0xe0,new Blob([element(0xb0,width),element(0xba,height)]));
  const track=element(0xae,new Blob([element(0xd7,1),element(0x73c5,1),element(0x83,1),
    element(0x86,'V_VP8'),element(0x23e383,Math.round(1e9/fps)),dimensions]));
  // Unknown segment size allows full laps larger than 256 MiB.
  return new Blob([header,bytes(0x18538067),new Uint8Array([1,255,255,255,255,255,255,255]),
    info,element(0x1654ae6b,track),...clusters],{type:'video/webm'});
}

export async function liveVideo(canvas:HTMLCanvasElement, fps:number, duration:number,
                                draw:(seconds:number)=>boolean) {
  const stream=canvas.captureStream(fps);
  const chunks:Blob[]=[];
  try {
    const recorder=new MediaRecorder(stream,{mimeType:'video/webm;codecs=vp8',videoBitsPerSecond:18000000});
    recorder.ondataavailable=e=>chunks.push(e.data);
    const finished=new Promise<Blob>((resolve,reject)=>{
      recorder.onstop=()=>resolve(new Blob(chunks,{type:'video/webm'}));
      recorder.onerror=()=>reject(Error('Recorder lost its video source.'));
    });
    recorder.start(1000);
    const start=performance.now();
    while(recorder.state==='recording') {
      const elapsed=(performance.now()-start)/1000;
      if(elapsed>=duration || !draw(elapsed)) break;
      await new Promise(resolve=>requestAnimationFrame(resolve));
    }
    if(recorder.state==='recording') recorder.stop();
    return await finished;
  } finally { for(const track of stream.getTracks()) track.stop(); }
}

export function download(blob:Blob,name:string) {
  const link=document.createElement('a');
  link.href=URL.createObjectURL(blob);
  link.download=name;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),60000);
}
