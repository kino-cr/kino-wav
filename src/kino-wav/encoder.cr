module Kino::WAV
  # Pure-Crystal streaming RIFF/WAVE encoder operating on any Crystal `IO`.
  # Supports PCM16, PCM24, IEEE Float32/Float64, A-law, u-law, IMA-ADPCM, and MS-ADPCM.
  # When *io* is seekable, `#finish` backpatches the exact RIFF, `fact`, and `data` chunk sizes;
  # for non-seekable streams, pass `total_frames:` or leave it nil to emit streaming `0xFFFFFFFF` sizes.
  class Encoder
    ADPCM_BLOCK_ALIGN = 1024

    getter sample_rate : Int32
    getter channels : Int32
    getter format : SampleFormat
    getter frames_written : Int64 = 0_i64
    getter? finished : Bool = false

    @io : IO
    @start_pos : Int64? = nil
    @fact_samples_pos : Int64? = nil
    @data_size_pos : Int64? = nil
    @header_bytes : Int64 = 44_i64
    @data_bytes : Int64 = 0_i64
    @block_align : Int32 = 0
    @samples_per_block : Int32 = 1
    @adpcm_buf : Slice(Int16) = Slice(Int16).empty
    @adpcm_buffered_frames : Int32 = 0
    @adpcm_block : Bytes = Bytes.empty
    @ima_step_indices : Slice(Int32) = Slice(Int32).empty

    def initialize(@io : IO, *, @sample_rate : Int32 = 48_000, @channels : Int32 = 2,
                   @format : SampleFormat = SampleFormat::PCM16, total_frames : Int64? = nil)
      raise ArgumentError.new("WAV sample rate must be positive") unless @sample_rate > 0
      if @format.adpcm?
        raise ArgumentError.new("#{@format} supports 1-2 channels, got #{@channels}") unless {1, 2}.includes?(@channels)
        @block_align = ADPCM_BLOCK_ALIGN
        @samples_per_block = if @format.imaadpcm?
                               1 + ((@block_align - 4 * @channels) * 2) // @channels
                             else
                               2 + ((@block_align - 7 * @channels) * 2) // @channels
                             end
        @adpcm_buf = Slice(Int16).new(@samples_per_block * @channels, 0_i16)
        @adpcm_block = Bytes.new(@block_align)
        @ima_step_indices = Slice(Int32).new(@channels, -1)
      else
        raise ArgumentError.new("WAV channels must be in 1..8, got #{@channels}") unless (1..8).includes?(@channels)
        @block_align = @channels * @format.bytes_per_sample
      end
      write_header(total_frames)
    end

    # Creates an `Encoder`, yields it to the block, and automatically calls `#finish`
    # on normal completion. Returns the block's value.
    def self.open(*args, **kwargs, &)
      encoder = new(*args, **kwargs)
      result = yield encoder
      encoder.finish
      result
    end

    # Writes interleaved `Float32` PCM samples in `[-1.0, 1.0]`.
    def write_interleaved(samples : Slice(Float32)) : Nil
      raise Error.new("WAV encoder is already finished") if @finished
      raise ArgumentError.new("Interleaved sample count must be a multiple of channels (#{@channels})") unless samples.size % @channels == 0
      return if samples.empty?

      le = IO::ByteFormat::LittleEndian
      case @format
      in .pcm16?
        buf = Bytes.new(samples.size * 2)
        samples.each_with_index do |sample, i|
          clamped = sample.finite? ? sample.clamp(-1.0_f32, 1.0_f32) : 0.0_f32
          scaled = (clamped * 32767.0_f32).round.to_i32.clamp(-32768, 32767).to_i16
          le.encode(scaled, buf[i * 2, 2])
        end
        @io.write(buf)
        @data_bytes += buf.size
      in .pcm24?
        buf = Bytes.new(samples.size * 3)
        samples.each_with_index do |sample, i|
          clamped = sample.finite? ? sample.clamp(-1.0_f32, 1.0_f32) : 0.0_f32
          v = (clamped * 8_388_607.0_f32).round.to_i32.clamp(-8_388_608, 8_388_607)
          off = i * 3
          buf[off] = (v & 0xFF).to_u8
          buf[off + 1] = ((v >> 8) & 0xFF).to_u8
          buf[off + 2] = ((v >> 16) & 0xFF).to_u8
        end
        @io.write(buf)
        @data_bytes += buf.size
      in .float32?
        buf = Bytes.new(samples.size * 4)
        samples.each_with_index do |sample, i|
          clamped = sample.finite? ? sample.clamp(-1.0_f32, 1.0_f32) : 0.0_f32
          le.encode(clamped, buf[i * 4, 4])
        end
        @io.write(buf)
        @data_bytes += buf.size
      in .float64?
        buf = Bytes.new(samples.size * 8)
        samples.each_with_index do |sample, i|
          clamped = sample.finite? ? sample.clamp(-1.0_f32, 1.0_f32).to_f64 : 0.0_f64
          le.encode(clamped, buf[i * 8, 8])
        end
        @io.write(buf)
        @data_bytes += buf.size
      in .a_law?
        buf = Bytes.new(samples.size) { |i| ::Kino::PCM::G711.encode_alaw(samples[i].finite? ? samples[i] : 0.0_f32) }
        @io.write(buf)
        @data_bytes += buf.size
      in .u_law?
        buf = Bytes.new(samples.size) { |i| ::Kino::PCM::G711.encode_ulaw(samples[i].finite? ? samples[i] : 0.0_f32) }
        @io.write(buf)
        @data_bytes += buf.size
      in .imaadpcm?, .msadpcm?
        write_adpcm_samples(samples)
      end

      @frames_written += samples.size // @channels
    end

    # Flushes any pending ADPCM block, backpatches RIFF/`fact`/`data` sizes if *io* is seekable, then flushes.
    def finish : Nil
      return if @finished
      flush_adpcm_block! if @format.adpcm? && @adpcm_buffered_frames > 0

      pad = @data_bytes.odd? ? 1_i64 : 0_i64
      riff_payload = (@header_bytes - 8_i64) + @data_bytes + pad
      if riff_payload > UInt32::MAX
        raise Error.new("WAV data size exceeds 4 GiB RIFF limit")
      end
      @io.write_byte(0_u8) if pad == 1
      if start = @start_pos
        le = IO::ByteFormat::LittleEndian
        end_pos = @io.pos
        @io.pos = start + 4
        @io.write_bytes(riff_payload.to_u32, le)
        if fact_pos = @fact_samples_pos
          @io.pos = fact_pos
          @io.write_bytes(@frames_written.to_u32, le)
        end
        if data_pos = @data_size_pos
          @io.pos = data_pos
          @io.write_bytes(@data_bytes.to_u32, le)
        end
        @io.pos = end_pos
      end
      @io.flush
      @finished = true
    end

    private def write_adpcm_samples(samples : Slice(Float32)) : Nil
      total_in_frames = samples.size // @channels
      frame_idx = 0
      while frame_idx < total_in_frames
        space = @samples_per_block - @adpcm_buffered_frames
        take = Math.min(space, total_in_frames - frame_idx)
        src_off = frame_idx * @channels
        dst_off = @adpcm_buffered_frames * @channels
        (take * @channels).times do |i|
          s = samples[src_off + i]
          clamped = s.finite? ? s.clamp(-1.0_f32, 1.0_f32) : 0.0_f32
          @adpcm_buf[dst_off + i] = (clamped * 32767.0_f32).round.to_i32.clamp(-32768, 32767).to_i16
        end
        @adpcm_buffered_frames += take
        frame_idx += take
        if @adpcm_buffered_frames == @samples_per_block
          flush_adpcm_block!
        end
      end
    end

    private def flush_adpcm_block! : Nil
      if @adpcm_buffered_frames < @samples_per_block
        @adpcm_buf[@adpcm_buffered_frames * @channels, (@samples_per_block - @adpcm_buffered_frames) * @channels].fill(0_i16)
      end
      if @format.imaadpcm?
        Codecs.encode_ima_block(@adpcm_buf, @samples_per_block, @channels, @adpcm_block, @ima_step_indices)
      else
        Codecs.encode_ms_adpcm_block(@adpcm_buf, @samples_per_block, @channels, @adpcm_block)
      end
      @io.write(@adpcm_block)
      @data_bytes += @block_align
      @adpcm_buffered_frames = 0
    end

    private def write_header(total_frames : Int64?) : Nil
      @start_pos = begin
        @io.pos.to_i64
      rescue IO::Error
        nil
      end
      le = IO::ByteFormat::LittleEndian

      if @format.adpcm?
        write_adpcm_header(total_frames, le)
      else
        write_pcm_header(total_frames, le)
      end
    end

    private def write_pcm_header(total_frames : Int64?, le : IO::ByteFormat) : Nil
      byte_rate = (@sample_rate * @block_align).to_u32
      @header_bytes = 44_i64

      data_size = if tf = total_frames
                    (tf * @block_align).to_u32
                  elsif @start_pos
                    0_u32
                  else
                    0xFFFFFFFF_u32
                  end
      riff_size = data_size == 0xFFFFFFFF_u32 ? 0xFFFFFFFF_u32 : (36_u32 + data_size)

      @io << "RIFF"
      @io.write_bytes(riff_size, le)
      @io << "WAVEfmt "
      @io.write_bytes(16_u32, le)
      @io.write_bytes(@format.wav_format_tag, le)
      @io.write_bytes(@channels.to_u16, le)
      @io.write_bytes(@sample_rate.to_u32, le)
      @io.write_bytes(byte_rate, le)
      @io.write_bytes(@block_align.to_u16, le)
      @io.write_bytes(@format.bits_per_sample, le)
      @io << "data"
      @data_size_pos = @start_pos ? @start_pos.not_nil! + 40_i64 : nil
      @io.write_bytes(data_size, le)
    end

    private def write_adpcm_header(total_frames : Int64?, le : IO::ByteFormat) : Nil
      byte_rate = ((@sample_rate.to_i64 * @block_align + @samples_per_block // 2) // @samples_per_block).to_u32
      fmt_chunk_size = @format.imaadpcm? ? 20_u32 : 50_u32
      include_fact = !@start_pos.nil? || !total_frames.nil?
      @header_bytes = 12_i64 + (8_i64 + fmt_chunk_size) + (include_fact ? 12_i64 : 0_i64) + 8_i64

      data_size = if tf = total_frames
                    blocks = tf <= 0 ? 0_i64 : (tf + @samples_per_block - 1) // @samples_per_block
                    (blocks * @block_align).to_u32
                  elsif @start_pos
                    0_u32
                  else
                    0xFFFFFFFF_u32
                  end
      riff_size = data_size == 0xFFFFFFFF_u32 ? 0xFFFFFFFF_u32 : ((@header_bytes - 8_i64) + data_size.to_i64).to_u32

      @io << "RIFF"
      @io.write_bytes(riff_size, le)
      @io << "WAVEfmt "
      @io.write_bytes(fmt_chunk_size, le)
      @io.write_bytes(@format.wav_format_tag, le)
      @io.write_bytes(@channels.to_u16, le)
      @io.write_bytes(@sample_rate.to_u32, le)
      @io.write_bytes(byte_rate, le)
      @io.write_bytes(@block_align.to_u16, le)
      @io.write_bytes(@format.bits_per_sample, le)

      if @format.imaadpcm?
        @io.write_bytes(2_u16, le) # cbSize
        @io.write_bytes(@samples_per_block.to_u16, le)
      else
        @io.write_bytes(32_u16, le) # cbSize
        @io.write_bytes(@samples_per_block.to_u16, le)
        @io.write_bytes(7_u16, le) # wNumCoef
        7.times do |i|
          @io.write_bytes(Codecs::MS_COEFF1[i].to_i16, le)
          @io.write_bytes(Codecs::MS_COEFF2[i].to_i16, le)
        end
      end

      if include_fact
        @io << "fact"
        @io.write_bytes(4_u32, le)
        @fact_samples_pos = @start_pos ? @start_pos.not_nil! + 12_i64 + 8_i64 + fmt_chunk_size + 8_i64 : nil
        @io.write_bytes((total_frames || 0_i64).to_u32, le)
      end

      @io << "data"
      @data_size_pos = @start_pos ? @start_pos.not_nil! + @header_bytes - 4_i64 : nil
      @io.write_bytes(data_size, le)
    end
  end

  # Encodes interleaved `Float32` PCM samples into *io*.
  def self.encode(io : IO, samples : Slice(Float32), *, sample_rate : Int32 = 48_000, channels : Int32 = 2,
                  format : SampleFormat = SampleFormat::PCM16) : Nil
    total_frames = channels > 0 ? (samples.size // channels).to_i64 : 0_i64
    enc = Encoder.new(io, sample_rate: sample_rate, channels: channels, format: format,
      total_frames: total_frames)
    enc.write_interleaved(samples)
    enc.finish
  end

  # Encodes interleaved `Float32` PCM samples to a `Bytes` buffer.
  def self.encode(samples : Slice(Float32), *, sample_rate : Int32 = 48_000, channels : Int32 = 2,
                  format : SampleFormat = SampleFormat::PCM16) : Bytes
    initial_cap = if format.adpcm?
                    96 + (samples.size // 2) + Encoder::ADPCM_BLOCK_ALIGN
                  else
                    44 + samples.size * format.bytes_per_sample
                  end
    io = IO::Memory.new(initial_cap)
    encode(io, samples, sample_rate: sample_rate, channels: channels, format: format)
    io.to_slice
  end
end
