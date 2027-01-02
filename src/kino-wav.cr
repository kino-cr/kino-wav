require "kino-pcm"

module Kino::WAV
  class Error < Exception
  end

  enum SampleFormat : UInt16
    PCM16    =  1_u16
    PCM24    =  2_u16
    Float32  =  3_u16
    Float64  =  4_u16
    ALaw     =  6_u16
    ULaw     =  7_u16
    MSADPCM  =  8_u16
    IMAADPCM = 17_u16

    def bits_per_sample : UInt16
      case self
      in .pcm16?    then 16_u16
      in .pcm24?    then 24_u16
      in .float32?  then 32_u16
      in .float64?  then 64_u16
      in .a_law?    then 8_u16
      in .u_law?    then 8_u16
      in .msadpcm?  then 4_u16
      in .imaadpcm? then 4_u16
      end
    end

    def bytes_per_sample : Int32
      bits_per_sample.to_i // 8
    end

    def wav_format_tag : UInt16
      case self
      in .pcm16?, .pcm24?     then 0x0001_u16
      in .msadpcm?            then 0x0002_u16
      in .float32?, .float64? then 0x0003_u16
      in .a_law?              then 0x0006_u16
      in .u_law?              then 0x0007_u16
      in .imaadpcm?           then 0x0011_u16
      end
    end

    def adpcm? : Bool
      imaadpcm? || msadpcm?
    end
  end

  record Decoded, samples : Slice(Float32), sample_rate : Int32, channels : Int32, bits_per_sample : Int32 do
    def frames : Int32
      @channels > 0 ? @samples.size // @channels : 0
    end
  end
end

require "./kino-wav/adpcm"
require "./kino-wav/encoder"
require "./kino-wav/decoder"
