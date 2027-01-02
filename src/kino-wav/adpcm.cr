module Kino::WAV
  # G.711 mu-law / A-law and Microsoft / IMA-ADPCM sample codecs.
  module Codecs
    IMA_INDEX_TABLE = StaticArray[
      -1, -1, -1, -1, 2, 4, 6, 8,
      -1, -1, -1, -1, 2, 4, 6, 8,
    ]

    IMA_STEP_TABLE = StaticArray[
      7, 8, 9, 10, 11, 12, 13, 14, 16, 17,
      19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
      50, 55, 60, 66, 73, 80, 88, 97, 107, 118,
      130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
      337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
      876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
      2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358,
      5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
      15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
    ]

    MS_ADAPT_TABLE = StaticArray[
      230, 230, 230, 230, 307, 409, 512, 614,
      768, 614, 512, 409, 307, 230, 230, 230,
    ]

    MS_COEFF1 = StaticArray[256, 512, 0, 192, 240, 460, 392]
    MS_COEFF2 = StaticArray[0, -256, 0, 64, 0, -208, -232]

    def self.ima_step(nibble : Int32, predictor : Int32, step_idx : Int32) : Tuple(Int32, Int32)
      step = IMA_STEP_TABLE[step_idx]
      diff = ((2 * (nibble & 7) + 1) * step) >> 3
      pred = (nibble & 8) != 0 ? (predictor - diff) : (predictor + diff)
      pred = pred.clamp(-32768, 32767)
      idx = (step_idx + IMA_INDEX_TABLE[nibble & 0x0F]).clamp(0, 88)
      {pred, idx}
    end

    def self.ima_encode_sample(target : Int32, predictor : Int32, step_idx : Int32) : Tuple(Int32, Int32, Int32)
      step = IMA_STEP_TABLE[step_idx]
      diff = target - predictor
      nibble = 0
      if diff < 0
        nibble = 8
        diff = -diff
      end
      q = (diff * 4) // step
      q = 7 if q > 7
      nibble |= q
      vpdiff = ((2 * q + 1) * step) >> 3
      pred = (nibble & 8) != 0 ? (predictor - vpdiff) : (predictor + vpdiff)
      pred = pred.clamp(-32768, 32767)
      idx = (step_idx + IMA_INDEX_TABLE[nibble]).clamp(0, 88)
      {nibble, pred, idx}
    end

    # Decodes one Microsoft IMA-ADPCM WAV block into interleaved Float32 samples.
    # Returns number of PCM frames decoded.
    def self.decode_ima_block(block : Bytes, channels : Int32, dst : Slice(Float32)) : Int32
      return 0 if block.size < channels * 4
      le = IO::ByteFormat::LittleEndian
      pred = Array(Int32).new(channels, 0)
      idx = Array(Int32).new(channels, 0)

      # Header: 4 bytes per channel (Int16 predictor, UInt8 step_idx, UInt8 reserved)
      channels.times do |channel|
        off = channel * 4
        pred[channel] = le.decode(Int16, block[off, 2]).to_i32
        idx[channel] = block[off + 2].to_i32.clamp(0, 88)
        dst[channel] = (pred[channel].to_f32 / 32768.0_f32).clamp(-1.0_f32, 1.0_f32)
      end

      frame = 1
      pos = channels * 4
      # Data consists of interleaved 4-byte (8-nibble) words per channel
      while pos + channels * 4 <= block.size
        channels.times do |channel|
          4.times do |byte_idx|
            byte = block[pos + channel * 4 + byte_idx].to_i32
            n0 = byte & 0x0F
            n1 = (byte >> 4) & 0x0F
            p0, i0 = ima_step(n0, pred[channel], idx[channel])
            p1, i1 = ima_step(n1, p0, i0)
            pred[channel] = p1
            idx[channel] = i1
            f0 = frame + byte_idx * 2
            f1 = f0 + 1
            dst[f0 * channels + channel] = (p0.to_f32 / 32768.0_f32).clamp(-1.0_f32, 1.0_f32) if f0 * channels + channel < dst.size
            dst[f1 * channels + channel] = (p1.to_f32 / 32768.0_f32).clamp(-1.0_f32, 1.0_f32) if f1 * channels + channel < dst.size
          end
        end
        frame += 8
        pos += channels * 4
      end
      frame
    end

    # Encodes one Microsoft IMA-ADPCM WAV block from interleaved Int16 PCM samples.
    # *step_indices* carries the per-channel step index across blocks; a negative entry
    # initializes the step index from the first sample delta of the block.
    def self.encode_ima_block(pcm : Slice(Int16), frames : Int32, channels : Int32,
                              dst : Bytes, step_indices : Slice(Int32)) : Nil
      le = IO::ByteFormat::LittleEndian
      pred = StaticArray(Int32, 2).new(0)
      idx = StaticArray(Int32, 2).new(0)

      # Header: 4 bytes per channel (Int16 predictor, UInt8 step_idx, UInt8 reserved)
      channels.times do |channel|
        p0 = frames > 0 ? pcm[channel].to_i32 : 0
        s_idx = step_indices[channel]
        if s_idx < 0
          diff = frames > 1 ? (pcm[channels + channel].to_i32 - p0).abs : 0
          target_step = diff // 2
          s_idx = 0
          while s_idx < 88 && IMA_STEP_TABLE[s_idx] < target_step
            s_idx += 1
          end
        else
          s_idx = s_idx.clamp(0, 88)
        end
        pred[channel] = p0
        idx[channel] = s_idx

        off = channel * 4
        le.encode(p0.to_i16, dst[off, 2])
        dst[off + 2] = s_idx.to_u8
        dst[off + 3] = 0_u8
      end

      frame = 1
      pos = channels * 4
      while pos + channels * 4 <= dst.size
        channels.times do |channel|
          p = pred[channel]
          i = idx[channel]
          4.times do |byte_idx|
            f0 = frame + byte_idx * 2
            f1 = f0 + 1
            t0 = f0 < frames ? pcm[f0 * channels + channel].to_i32 : 0
            t1 = f1 < frames ? pcm[f1 * channels + channel].to_i32 : 0
            n0, p, i = ima_encode_sample(t0, p, i)
            n1, p, i = ima_encode_sample(t1, p, i)
            dst[pos + channel * 4 + byte_idx] = ((n0 & 0x0F) | ((n1 & 0x0F) << 4)).to_u8
          end
          pred[channel] = p
          idx[channel] = i
        end
        frame += 8
        pos += channels * 4
      end

      channels.times { |channel| step_indices[channel] = idx[channel] }
    end

    # Decodes one Microsoft MS-ADPCM WAV block into interleaved Float32 samples.
    def self.decode_ms_adpcm_block(block : Bytes, channels : Int32, dst : Slice(Float32)) : Int32
      hdr_size = channels * 7
      return 0 if block.size < hdr_size
      le = IO::ByteFormat::LittleEndian

      bpred = Array(Int32).new(channels) { |channel| block[channel].to_i32.clamp(0, 6) }
      delta = Array(Int32).new(channels) { |channel| le.decode(Int16, block[channels + channel * 2, 2]).to_i32 }
      s1 = Array(Int32).new(channels) { |channel| le.decode(Int16, block[channels * 3 + channel * 2, 2]).to_i32 }
      s2 = Array(Int32).new(channels) { |channel| le.decode(Int16, block[channels * 5 + channel * 2, 2]).to_i32 }

      channels.times do |channel|
        dst[channel] = (s2[channel].to_f32 / 32768.0_f32).clamp(-1.0_f32, 1.0_f32)
        dst[channels + channel] = (s1[channel].to_f32 / 32768.0_f32).clamp(-1.0_f32, 1.0_f32)
      end

      frame = 2
      pos = hdr_size
      if channels == 1
        while pos < block.size
          byte = block[pos].to_i32
          {byte >> 4, byte & 0x0F}.each do |nib|
            signed_nib = nib >= 8 ? (nib - 16) : nib
            pred = ((s1[0] * MS_COEFF1[bpred[0]]) + (s2[0] * MS_COEFF2[bpred[0]])).tdiv(256)
            pred += signed_nib * delta[0]
            pred = pred.clamp(-32768, 32767)
            s2[0] = s1[0]
            s1[0] = pred
            delta[0] = Math.max(16, ((MS_ADAPT_TABLE[nib].to_i64 * delta[0]) // 256).clamp(16_i64, (Int32::MAX // 768).to_i64).to_i32)
            dst[frame] = (pred.to_f32 / 32768.0_f32).clamp(-1.0_f32, 1.0_f32) if frame < dst.size
            frame += 1
          end
          pos += 1
        end
      else
        while pos < block.size
          byte = block[pos].to_i32
          { {0, byte >> 4}, {1, byte & 0x0F} }.each do |channel, nib|
            signed_nib = nib >= 8 ? (nib - 16) : nib
            pred = ((s1[channel] * MS_COEFF1[bpred[channel]]) + (s2[channel] * MS_COEFF2[bpred[channel]])).tdiv(256)
            pred += signed_nib * delta[channel]
            pred = pred.clamp(-32768, 32767)
            s2[channel] = s1[channel]
            s1[channel] = pred
            delta[channel] = Math.max(16, ((MS_ADAPT_TABLE[nib].to_i64 * delta[channel]) // 256).clamp(16_i64, (Int32::MAX // 768).to_i64).to_i32)
            dst[frame * 2 + channel] = (pred.to_f32 / 32768.0_f32).clamp(-1.0_f32, 1.0_f32) if frame * 2 + channel < dst.size
          end
          frame += 1
          pos += 1
        end
      end
      frame
    end

    # Encodes one Microsoft MS-ADPCM WAV block from interleaved Int16 PCM samples.
    # Evaluates all 7 standard predictor coefficient pairs per channel and selects
    # the predictor minimizing squared reconstruction error.
    def self.encode_ms_adpcm_block(pcm : Slice(Int16), frames : Int32, channels : Int32, dst : Bytes) : Nil
      le = IO::ByteFormat::LittleEndian
      hdr_size = channels * 7
      data_bytes = dst.size - hdr_size
      nibbles_per_ch = channels == 1 ? data_bytes * 2 : data_bytes

      best_nibbles = Array(Bytes).new(channels) { Bytes.new(nibbles_per_ch) }
      trial_nibbles = Bytes.new(nibbles_per_ch)

      channels.times do |channel|
        s2_init = frames > 0 ? pcm[channel].to_i32 : 0
        s1_init = frames > 1 ? pcm[channels + channel].to_i32 : 0

        best_pred = 0
        best_delta = 16
        best_sse = Int64::MAX

        7.times do |p|
          c1 = MS_COEFF1[p]
          c2 = MS_COEFF2[p]

          # Estimate initial delta from open-loop residuals at start of block
          est_count = Math.min(frames, 18) - 2
          init_delta = 16
          if est_count > 0
            err_sum = 0_i64
            2.upto(2 + est_count - 1) do |f|
              t = pcm[f * channels + channel].to_i32
              p1 = pcm[(f - 1) * channels + channel].to_i32
              p2 = pcm[(f - 2) * channels + channel].to_i32
              pr = ((p1 * c1) + (p2 * c2)).tdiv(256)
              err_sum += (t - pr).abs
            end
            init_delta = ((err_sum // est_count) // 2).clamp(16_i64, 32767_i64).to_i32
          end

          s1 = s1_init
          s2 = s2_init
          delta = init_delta
          sse = 0_i64

          nibbles_per_ch.times do |k|
            f = k + 2
            target = f < frames ? pcm[f * channels + channel].to_i32 : 0
            pred = ((s1 * c1) + (s2 * c2)).tdiv(256)
            err = target - pred
            bias = delta >> 1
            q = if err >= 0
                  (err + bias) // delta
                else
                  -(((-err) + bias) // delta)
                end
            q = q.clamp(-8, 7)
            nib = q < 0 ? (q + 16) : q
            recon = (pred + q * delta).clamp(-32768, 32767)
            d = (target - recon).to_i64
            sse += d * d
            trial_nibbles[k] = nib.to_u8
            s2 = s1
            s1 = recon
            delta = ((MS_ADAPT_TABLE[nib].to_i64 * delta) // 256).clamp(16_i64, (Int32::MAX // 768).to_i64).to_i32
          end

          if sse < best_sse
            best_sse = sse
            best_pred = p
            best_delta = init_delta
            best_nibbles[channel].copy_from(trial_nibbles)
          end
        end

        dst[channel] = best_pred.to_u8
        le.encode(best_delta.to_i16, dst[channels + channel * 2, 2])
        le.encode(s1_init.to_i16, dst[channels * 3 + channel * 2, 2])
        le.encode(s2_init.to_i16, dst[channels * 5 + channel * 2, 2])
      end

      if channels == 1
        nibs = best_nibbles[0]
        data_bytes.times do |i|
          dst[hdr_size + i] = ((nibs[i * 2] << 4) | nibs[i * 2 + 1]).to_u8
        end
      else
        nibs0 = best_nibbles[0]
        nibs1 = best_nibbles[1]
        data_bytes.times do |i|
          dst[hdr_size + i] = ((nibs0[i] << 4) | nibs1[i]).to_u8
        end
      end
    end
  end
end
