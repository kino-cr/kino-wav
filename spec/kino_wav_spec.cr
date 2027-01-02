require "spec"
require "json"
require "../src/kino-wav"

private class NonSeekableIO < IO
  def initialize(@inner : IO)
  end

  def read(slice : Bytes) : Int32
    @inner.read(slice)
  end

  def write(slice : Bytes) : Nil
    @inner.write(slice)
  end
end

private def wav_correlation(a : Slice(Float32), b : Slice(Float32)) : Float64
  n = Math.min(a.size, b.size)
  return 0.0 if n == 0
  dot = 0.0
  na = 0.0
  nb = 0.0
  n.times do |i|
    av = a[i].to_f64
    bv = b[i].to_f64
    dot += av * bv
    na += av * av
    nb += bv * bv
  end
  denom = Math.sqrt(na * nb)
  denom > 0.0 ? dot / denom : 0.0
end

describe Kino::WAV do
  it "round-trips PCM16, PCM24, Float32, Float64, A-law, and u-law mono & stereo over IO streams" do
    samples = Slice(Float32).new(960) do |i|
      ch = i % 2
      frame = i // 2
      freq = ch == 0 ? 440.0 : 660.0
      (Math.sin(2.0 * Math::PI * freq * frame / 48_000.0) * 0.75).to_f32
    end

    [
      {Kino::WAV::SampleFormat::PCM16, 1e-4_f32},
      {Kino::WAV::SampleFormat::PCM24, 1e-6_f32},
      {Kino::WAV::SampleFormat::Float32, 1e-7_f32},
      {Kino::WAV::SampleFormat::Float64, 1e-7_f32},
      {Kino::WAV::SampleFormat::ALaw, 0.05_f32},
      {Kino::WAV::SampleFormat::ULaw, 0.05_f32},
    ].each do |fmt, tol|
      io = IO::Memory.new
      Kino::WAV.encode(io, samples, sample_rate: 48_000, channels: 2, format: fmt)
      io.rewind
      dec = Kino::WAV.decode(io)
      dec.sample_rate.should eq(48_000)
      dec.channels.should eq(2)
      dec.bits_per_sample.should eq(fmt.bits_per_sample.to_i)
      dec.frames.should eq(480)
      samples.size.times do |i|
        (dec.samples[i] - samples[i]).abs.should be <= tol
      end
      wav_correlation(samples, dec.samples).should be > 0.995
    end
  end

  it "supports bounded streaming reads, non-seekable streams, and seeking on seekable IOs" do
    samples = Slice(Float32).new(20) { |i| ((i - 10) / 10.0).to_f32 }
    wav = Kino::WAV.encode(samples, sample_rate: 24_000, channels: 2, format: Kino::WAV::SampleFormat::Float32)

    # Seekable IO
    dec = Kino::WAV::Decoder.new(IO::Memory.new(wav, writeable: false))
    dec.total_frames.should eq(10)
    buf = Slice(Float32).new(6) # 3 stereo frames
    dec.read(buf).should eq(3)
    buf[0].should be_close(-1.0_f32, 1e-6_f32)
    dec.seek(5)
    dec.read(buf).should eq(3)
    buf[0].should be_close(0.0_f32, 1e-6_f32)
    dec.seek(0)
    dec.read(buf).should eq(3)
    buf[0].should be_close(-1.0_f32, 1e-6_f32)

    # Non-seekable IO stream
    stream_buf = IO::Memory.new
    non_seek_out = NonSeekableIO.new(stream_buf)
    enc = Kino::WAV::Encoder.new(non_seek_out, sample_rate: 24_000, channels: 2, format: Kino::WAV::SampleFormat::Float32)
    enc.write_interleaved(samples)
    enc.finish
    stream_buf.rewind
    stream_decoded = Kino::WAV.decode(NonSeekableIO.new(stream_buf))
    stream_decoded.frames.should eq(10)
    stream_decoded.samples[0].should be_close(-1.0_f32, 1e-6_f32)
  end

  it "decodes ffmpeg-generated IMA-ADPCM, MS-ADPCM, u-law, and A-law WAVs" do
    ffmpeg = Process.find_executable("ffmpeg")
    next unless ffmpeg

    sr = 22_050
    frames = 4410
    stereo = Slice(Float32).new(frames * 2) do |i|
      ch = i % 2
      f = i // 2
      freq = ch == 0 ? 440.0 : 554.37
      (Math.sin(2.0 * Math::PI * freq * f / sr) * 0.65).to_f32
    end

    src_tmp = File.tempfile("kino-wav-src", ".wav")
    begin
      File.open(src_tmp.path, "wb") { |io| Kino::WAV.encode(io, stereo, sample_rate: sr, channels: 2) }
      ["adpcm_ima_wav", "adpcm_ms", "pcm_mulaw", "pcm_alaw"].each do |codec|
        out_tmp = File.tempfile("kino-wav-#{codec}", ".wav")
        begin
          status = Process.run(ffmpeg, ["-y", "-v", "error", "-i", src_tmp.path, "-c:a", codec, out_tmp.path], output: Process::Redirect::Close, error: Process::Redirect::Close)
          status.success?.should be_true

          dec = File.open(out_tmp.path, "rb") { |io| Kino::WAV.decode(io) }
          dec.sample_rate.should eq(sr)
          dec.channels.should eq(2)
          dec.frames.should be >= (frames - 64)
          wav_correlation(stereo, dec.samples).should be > 0.98

          # Also test seeking inside ADPCM / G.711 streams
          File.open(out_tmp.path, "rb") do |io|
            d = Kino::WAV::Decoder.new(io)
            d.seek(1000_i64)
            chunk = Slice(Float32).new(512 * 2)
            read_frames = d.read(chunk)
            read_frames.should eq(512)
            wav_correlation(stereo[1000 * 2, 512 * 2], chunk).should be > 0.97
          end
        ensure
          out_tmp.delete
        end
      end
    ensure
      src_tmp.delete
    end
  end

  it "validates with ffprobe and rejects invalid/truncated streams" do
    samples = Slice(Float32).new(4800) { |i| (Math.sin(2.0 * Math::PI * 440.0 * (i // 2) / 48_000.0) * 0.5).to_f32 }
    tmp = File.tempfile("kino-wav-spec", ".wav")
    begin
      File.open(tmp.path, "wb") { |io| Kino::WAV.encode(io, samples, sample_rate: 48_000, channels: 2) }
      if ffprobe = Process.find_executable("ffprobe")
        stdout = IO::Memory.new
        status = Process.run(ffprobe, ["-v", "error", "-show_streams", "-of", "json", tmp.path], output: stdout, error: Process::Redirect::Close)
        status.success?.should be_true
        s = JSON.parse(stdout.to_s)["streams"][0]
        s["codec_name"].as_s.should eq("pcm_s16le")
        s["sample_rate"].as_s.should eq("48000")
        s["channels"].as_i.should eq(2)
      end
    ensure
      tmp.delete
    end

    expect_raises(Kino::WAV::Error) { Kino::WAV.decode(Bytes[1, 2, 3]) }
    expect_raises(Kino::WAV::Error) { Kino::WAV.decode(Kino::WAV.encode(samples), max_frames: 10) }
  end

  it "decodes and seeks 64-bit IEEE float WAVs including edge values and WAVE_FORMAT_EXTENSIBLE" do
    # Seekable and non-seekable 64-bit float round-trip with seeking
    samples = Slice(Float32).new(40) { |i| ((i - 20) / 20.0).to_f32 }
    wav = Kino::WAV.encode(samples, sample_rate: 48_000, channels: 2, format: Kino::WAV::SampleFormat::Float64)

    dec = Kino::WAV::Decoder.new(IO::Memory.new(wav, writeable: false))
    dec.bits_per_sample.should eq(64)
    dec.channels.should eq(2)
    dec.sample_rate.should eq(48_000)
    dec.total_frames.should eq(20_i64)

    buf = Slice(Float32).new(6) # 3 stereo frames
    dec.read(buf).should eq(3)
    dec.current_frame.should eq(3_i64)
    buf[0].should be_close(-1.0_f32, 1e-6_f32)
    buf[1].should be_close(-0.95_f32, 1e-6_f32)

    dec.seek(10_i64)
    dec.current_frame.should eq(10_i64)
    dec.read(buf).should eq(3)
    buf[0].should be_close(0.0_f32, 1e-6_f32)
    buf[1].should be_close(0.05_f32, 1e-6_f32)

    dec.seek(0_i64)
    dec.read(buf).should eq(3)
    buf[0].should be_close(-1.0_f32, 1e-6_f32)

    # Non-seekable stream
    non_seek = Kino::WAV.decode(NonSeekableIO.new(IO::Memory.new(wav, writeable: false)))
    non_seek.bits_per_sample.should eq(64)
    non_seek.frames.should eq(20)
    non_seek.samples[20].should be_close(0.0_f32, 1e-6_f32)

    # Hand-crafted WAVE_FORMAT_EXTENSIBLE 64-bit IEEE float with clamping & non-finite values
    raw_values = [0.25_f64, -0.5_f64, 1.0e300_f64, -2.5_f64, Float64::NAN, Float64::INFINITY]
    le = IO::ByteFormat::LittleEndian
    data_size = (raw_values.size * 8).to_u32
    ext_io = IO::Memory.new
    ext_io << "RIFF"
    ext_io.write_bytes(12_u32 + 48_u32 + 8_u32 + data_size - 8_u32, le)
    ext_io << "WAVEfmt "
    ext_io.write_bytes(40_u32, le)
    ext_io.write_bytes(Kino::WAV::Decoder::FORMAT_EXTENSIBLE, le) # wFormatTag
    ext_io.write_bytes(2_u16, le)                                 # nChannels
    ext_io.write_bytes(48_000_u32, le)                            # nSamplesPerSec
    ext_io.write_bytes(768_000_u32, le)                           # nAvgBytesPerSec
    ext_io.write_bytes(16_u16, le)                                # nBlockAlign
    ext_io.write_bytes(64_u16, le)                                # wBitsPerSample
    ext_io.write_bytes(22_u16, le)                                # cbSize
    ext_io.write_bytes(64_u16, le)                                # wValidBitsPerSample
    ext_io.write_bytes(3_u32, le)                                 # dwChannelMask
    ext_io.write_bytes(Kino::WAV::Decoder::FORMAT_IEEE_FLOAT, le) # SubFormat tag
    ext_io.write(Bytes[0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71])
    ext_io << "data"
    ext_io.write_bytes(data_size, le)
    raw_values.each { |v| ext_io.write_bytes(v, le) }

    ext_dec = Kino::WAV.decode(ext_io.to_slice)
    ext_dec.bits_per_sample.should eq(64)
    ext_dec.channels.should eq(2)
    ext_dec.frames.should eq(3)
    ext_dec.samples[0].should be_close(0.25_f32, 1e-6_f32)
    ext_dec.samples[1].should be_close(-0.5_f32, 1e-6_f32)
    ext_dec.samples[2].should eq(1.0_f32)
    ext_dec.samples[3].should eq(-1.0_f32)
    ext_dec.samples[4].should eq(0.0_f32)
    ext_dec.samples[5].should eq(0.0_f32)

    # Reject invalid block_align for 64-bit float
    bad_align = wav.dup
    le.encode(8_u16, bad_align[32, 2]) # stereo 64-bit float requires block_align >= 16
    expect_raises(Kino::WAV::Error, /block_align/) { Kino::WAV.decode(bad_align) }

    # Reject unsupported float bit depth (e.g. 16-bit IEEE float)
    bad_depth = wav.dup
    le.encode(16_u16, bad_depth[34, 2])
    expect_raises(Kino::WAV::Error, /bit depth/) { Kino::WAV.decode(bad_depth) }
  end

  it "decodes ffmpeg-generated 64-bit IEEE float WAVs and passes ffprobe validation" do
    ffmpeg = Process.find_executable("ffmpeg")
    next unless ffmpeg

    # Mono 440 Hz sine generated directly by ffmpeg as pcm_f64le
    mono_tmp = File.tempfile("kino-wav-f64-mono", ".wav")
    begin
      status = Process.run(
        ffmpeg,
        ["-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.2", "-c:a", "pcm_f64le", mono_tmp.path],
        output: Process::Redirect::Close,
        error: Process::Redirect::Close
      )
      status.success?.should be_true

      dec = File.open(mono_tmp.path, "rb") { |io| Kino::WAV.decode(io) }
      dec.sample_rate.should eq(48_000)
      dec.channels.should eq(1)
      dec.bits_per_sample.should eq(64)
      dec.frames.should eq(9600)

      expected = Slice(Float32).new(9600) { |i| Math.sin(2.0 * Math::PI * 440.0 * i / 48_000.0).to_f32 }
      wav_correlation(expected, dec.samples).should be > 0.9999
      dec.samples.max_of(&.abs).should be_close(0.125_f32, 0.01_f32)

      # Seek inside the ffmpeg-generated 64-bit float WAV
      File.open(mono_tmp.path, "rb") do |io|
        d = Kino::WAV::Decoder.new(io)
        d.total_frames.should eq(9600_i64)
        d.seek(2400_i64)
        chunk = Slice(Float32).new(512)
        d.read(chunk).should eq(512)
        chunk.should eq(dec.samples[2400, 512])
        wav_correlation(expected[2400, 512], chunk).should be > 0.9999
      end
    ensure
      mono_tmp.delete
    end

    # 6-channel pcm_f64le triggers WAVE_FORMAT_EXTENSIBLE in ffmpeg
    ext_tmp = File.tempfile("kino-wav-f64-ext", ".wav")
    begin
      status = Process.run(
        ffmpeg,
        ["-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.1", "-ac", "6", "-c:a", "pcm_f64le", ext_tmp.path],
        output: Process::Redirect::Close,
        error: Process::Redirect::Close
      )
      status.success?.should be_true

      dec = File.open(ext_tmp.path, "rb") { |io| Kino::WAV.decode(io) }
      dec.sample_rate.should eq(48_000)
      dec.channels.should eq(6)
      dec.bits_per_sample.should eq(64)
      dec.frames.should eq(4800)
    ensure
      ext_tmp.delete
    end

    # Verify ffprobe accepts our encoded Float64 WAV as pcm_f64le
    if ffprobe = Process.find_executable("ffprobe")
      enc_tmp = File.tempfile("kino-wav-f64-enc", ".wav")
      begin
        samples = Slice(Float32).new(4800) { |i| (Math.sin(2.0 * Math::PI * 440.0 * (i // 2) / 48_000.0) * 0.5).to_f32 }
        File.open(enc_tmp.path, "wb") { |io| Kino::WAV.encode(io, samples, sample_rate: 48_000, channels: 2, format: Kino::WAV::SampleFormat::Float64) }
        stdout = IO::Memory.new
        status = Process.run(ffprobe, ["-v", "error", "-show_streams", "-of", "json", enc_tmp.path], output: stdout, error: Process::Redirect::Close)
        status.success?.should be_true
        s = JSON.parse(stdout.to_s)["streams"][0]
        s["codec_name"].as_s.should eq("pcm_f64le")
        s["sample_rate"].as_s.should eq("48000")
        s["channels"].as_i.should eq(2)
      ensure
        enc_tmp.delete
      end
    end
  end

  it "auto-finishes streams with Encoder.open, returns block value, and tolerates manual finish" do
    samples = Slice(Float32).new(480) { |i| (Math.sin(2.0 * Math::PI * 440.0 * (i // 2) / 48_000.0) * 0.5).to_f32 }

    io = IO::Memory.new
    ret = Kino::WAV::Encoder.open(io, sample_rate: 48_000, channels: 2) do |enc|
      enc.write_interleaved(samples)
      :wav_done
    end
    ret.should eq(:wav_done)
    io.rewind
    dec = Kino::WAV.decode(io)
    dec.sample_rate.should eq(48_000)
    dec.channels.should eq(2)
    dec.frames.should eq(240)
    wav_correlation(samples, dec.samples).should be > 0.995

    io2 = IO::Memory.new
    ret2 = Kino::WAV::Encoder.open(io2, sample_rate: 48_000, channels: 2) do |enc|
      enc.write_interleaved(samples)
      enc.finish
      42
    end
    ret2.should eq(42)
    io2.rewind
    dec2 = Kino::WAV.decode(io2)
    dec2.frames.should eq(240)
    wav_correlation(samples, dec2.samples).should be > 0.995
  end
end
